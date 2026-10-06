import argparse
import heapq
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_bigram_explore import ROOT, _ds, build_cooccur_table, score_items
from diag_oracle_c1_probe import _group, _leak_free_rep_ratio
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from analysis.lib.precompute import build_user_index
from analysis.lib.depth import compute_depth
TOP_K, HIT_KS, N_TEST = (10, (1, 3, 5, 10), 10)
METHODS = ('random', 'popularity', 'cooccur')

def round_robin(plists):
    merged, seen = ([], set())
    for rank in range(max((len(x) for x in plists), default=0)):
        for pl in plists:
            if rank < len(pl) and pl[rank] not in seen:
                seen.add(pl[rank])
                merged.append(pl[rank])
        if len(merged) >= TOP_K:
            break
    return merged[:TOP_K]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--oracle_json', default=None)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    ds = _ds(args.processed_dir, 'test')
    user_index = build_user_index(ds)
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        all_sessions = pickle.load(f)
    sid_to_tracks = defaultdict(list)
    cluster_items = defaultdict(list)
    for tid, codes in zip(ds.track_id_list, ds.codebooks):
        sid_to_tracks[tuple((int(c) for c in codes))].append(tid)
        cluster_items[int(codes[0])].append(tid)
    _sorted = {'key': None, 'd': {}}

    def sorted_cluster(c1, pop, key):
        if _sorted['key'] != key:
            _sorted['key'], _sorted['d'] = (key, {})
        if c1 not in _sorted['d']:
            _sorted['d'][c1] = sorted(cluster_items[c1], key=lambda t: (-pop.get(t, 0), t))
        return _sorted['d'][c1]
    rng = np.random.default_rng(args.seed)
    rows = []
    lists = {m: defaultdict(list) for m in METHODS}
    registry = {}
    from timesafe_cooc import time_safe_stream
    for _si, s, tbls, pop, pop_common in time_safe_stream(ds.samples, all_sessions, 'test', [args.window]):
        table = tbls[args.window]
        sid_key = str(s['user_id'])
        base_uid, sess_i = (int(x) for x in sid_key.split('@'))
        exp = [(t, tuple((int(c) for c in sid))) for t, sid, fl in zip(s['target_track_ids'], s['target_sids'], s['is_repeat_flags']) if not fl]
        if not exp:
            continue
        uidx = user_index.get(base_uid)
        if uidx is None:
            continue
        registry[sid_key] = {'target_track_ids': s['target_track_ids'], 'is_repeat_flags': s['is_repeat_flags'], 'user_history_set': s['user_history_set']}
        hset = s['user_history_set']
        sc = score_items(s.get('history_track_ids', []), table, 10, 1.0)
        target_idx = uidx['n_sessions'] - N_TEST + sess_i
        grp = _group(_leak_free_rep_ratio(uidx))
        cand_cache = {}
        for tid, sid_t in exp:
            c1 = sid_t[0]
            if c1 not in cand_cache:
                cands = [t for t in sorted_cluster(c1, pop, id(pop_common)) if t not in hset]
                scored = heapq.nlargest(TOP_K, ((sc[t], pop.get(t, 0), t) for t in cands if t in sc))
                co = [t for _, _, t in scored]
                for t in cands:
                    if len(co) >= TOP_K:
                        break
                    if t not in co:
                        co.append(t)
                cand_cache[c1] = (len(cands), {'popularity': cands[:TOP_K], 'cooccur': co, 'random': [cands[i] for i in rng.choice(len(cands), min(TOP_K, len(cands)), replace=False)] if cands else []})
            n_cand, method_lists = cand_cache[c1]
            equiv = set(sid_to_tracks.get(sid_t, [])) | {tid}
            row = {'n_cand': n_cand, 'depth_bin': 'depth0' if compute_depth(sid_t, target_idx, uidx['first_seen_c1'], uidx['first_seen_c1c2'], uidx['first_seen_c1c3'], uidx['first_seen_full']) == 0 else 'depth1+', 'group': grp, 'random_expected_hit@10': min(1.0, TOP_K / n_cand) if n_cand else 0.0}
            for m, lst in method_lists.items():
                rank = next((i + 1 for i, t in enumerate(lst) if t in equiv), None)
                for k in HIT_KS:
                    row[f'{m}_hit@{k}'] = int(rank is not None and rank <= k)
                lists[m][sid_key].append(lst)
            rows.append(row)

    def mean(key, sel=None):
        vals = [r[key] for r in rows if sel is None or sel(r)]
        return float(np.mean(vals)) if vals else None
    result = {'tag': args.tag, 'window': args.window, 'n_probes': len(rows), 'n_samples': len(registry), 'n_cand_deciles': [float(x) for x in np.percentile([r['n_cand'] for r in rows], np.arange(0, 101, 10))], 'random_expected_hit@10': mean('random_expected_hit@10'), 'methods': {}}
    for m in METHODS:
        preds = {k: {**registry[k], 'rec_track_ids': round_robin(v)} for k, v in lists[m].items()}
        metrics = compute_repeat_explore_metrics(preds)
        result['methods'][m] = {'pooled_hit@k': {f'@{k}': mean(f'{m}_hit@{k}') for k in HIT_KS}, 'pooled_hit@10_by_depth_bin': {b: mean(f'{m}_hit@10', lambda r, b=b: r['depth_bin'] == b) for b in ('depth0', 'depth1+')}, 'pooled_hit@10_by_group': {g: mean(f'{m}_hit@10', lambda r, g=g: r['group'] == g) for g in ('heavy', 'balanced', 'explorer')}, 'per_sample_Recall^Exp@10': metrics.get('Recall^Exp@10')}
    if args.oracle_json and (ROOT / args.oracle_json).exists():
        o = json.load(open(ROOT / args.oracle_json))
        result['oracle_tiger'] = {'pooled_hit@k': o['pooled_hit@k'], 'pooled_hit@10_by_depth_bin': o['pooled_hit@10_by_depth_bin'], 'pooled_hit@10_by_group': o['pooled_hit@10_by_group'], 'per_sample_Recall^Exp@10': o['per_user_oracle_recall_exp']['Recall^Exp@10'], 'n_probes': o['n_probes']}
    print(json.dumps(result, indent=2))
    out_dir = ROOT / 'results/audit/t06'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f'{args.tag}_cluster_baseline.json', 'w') as f:
        json.dump(result, f, indent=2)
if __name__ == '__main__':
    main()
