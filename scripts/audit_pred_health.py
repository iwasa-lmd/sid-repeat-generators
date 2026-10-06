import argparse
import importlib.util
import json
import pickle
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
N_TEST, K, MIN_SESSIONS = (10, 10, 50)
PROCESSED = {'music4all': ROOT / 'processed', 'yambda': ROOT / 'processed/yambda'}
PRED_NAMES = ['test_predictions.pkl', 'test_predictions_graph.pkl']
RUNS = {'music4all': {'TIGER': 'out/tiger/music4all/seed42', 'LETTER': 'out/letter/music4all/seed42', 'DIGER': 'out/diger/music4all/seed42', 'FusID': 'out/fusid/music4all/seed42', 'RPG': 'out/rpg/music4all/seed42', 'SASRec': 'out/sasrec/music4all/seed42', 'BERT4Rec': 'out/bert4rec/music4all/seed42', 'FDSA': 'out/fdsa/music4all/seed42', 'HSTU': 'out/hstu/music4all/seed42'}, 'yambda': {'TIGER': 'out/tiger/yambda/seed42', 'LETTER': 'out/letter/yambda/seed42', 'DIGER': 'out/diger/yambda/seed42', 'RPG': 'out/rpg/yambda/seed42', 'SASRec': 'out/sasrec/yambda/seed42', 'BERT4Rec': 'out/bert4rec/yambda/seed42', 'FDSA': 'out/fdsa/yambda/seed42', 'HSTU': 'out/hstu/yambda/seed42'}}
METRIC_KEYS = ['Recall@10', 'NDCG@10', 'Recall^Rep@10', 'NDCG^Rep@10', 'Recall^Exp@10', 'NDCG^Exp@10', 'RepRatio_pred', 'RepRatio_truth', 'RepBias', 'n_users']
PER_SAMPLE_KEYS = ['recall', 'ndcg', 'recall_rep', 'ndcg_rep', 'recall_exp', 'ndcg_exp', 'rep_ratio_pred', 'rep_ratio_truth', 'rep_bias', 'has_repeat_target', 'has_explore_target']

def load_eval_module():
    spec = importlib.util.spec_from_file_location('repeat_explore_eval', ROOT / 'eval/repeat_explore_eval.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def audit_one(preds, user_sessions, catalog, ev, align_index=None):
    by_user = defaultdict(list)
    for key in preds:
        base, i = str(key).split('@')
        by_user[base].append((int(i), key))
    uid_lookup = {str(u): u for u in user_sessions}
    rows, keys = ([], [])
    h = defaultdict(int)
    global_items = set()
    for base in sorted(by_user, key=lambda b: (len(b), b)):
        sessions = user_sessions[uid_lookup[base]]
        n = len(sessions)
        todo = dict(by_user[base])
        hist = {t for s in sessions[:n - N_TEST] for t in s['track_ids']}
        for i in range(N_TEST):
            key = todo.get(i)
            targets = None
            if key is not None:
                p = preds[key]
                targets = list(p['target_track_ids'])
                if align_index is not None:
                    targets = [t for t in sessions[n - N_TEST + i]['track_ids'] if t in align_index][:K]
                    h['aligned_dropped_samples'] += not targets
            if targets:
                flags = [t in hist for t in targets]
                rec = list(p['rec_track_ids'])[:K]
                valid = [r for r in rec if r is not None]
                h['samples'] += 1
                h['short_lists'] += len(rec) < K
                h['slots'] += K
                h['none_slots'] += K - len(rec) + (len(rec) - len(valid))
                h['valid_slots'] += len(valid)
                h['dup_slots'] += len(valid) - len(set(valid))
                h['unique_per_list_sum'] += len(set(valid))
                h['out_of_catalog_slots'] += sum((r not in catalog for r in valid))
                if align_index is None:
                    h['flag_mismatch_samples'] += list(p['is_repeat_flags']) != flags
                global_items.update(valid)
                m = ev.evaluate_user(rec, targets, flags, k=K, user_history_set=hist)
                rows.append([float(m[k]) for k in PER_SAMPLE_KEYS])
                keys.append(key)
            hist |= set(sessions[n - N_TEST + i]['track_ids'])
    arr = np.array(rows)
    col = {k: arr[:, j] for j, k in enumerate(PER_SAMPLE_KEYS)}
    has_rep, has_exp = (col['has_repeat_target'] > 0, col['has_explore_target'] > 0)
    recomputed = {'Recall@10': col['recall'].mean(), 'NDCG@10': col['ndcg'].mean(), 'Recall^Rep@10': col['recall_rep'][has_rep].mean(), 'NDCG^Rep@10': col['ndcg_rep'][has_rep].mean(), 'Recall^Exp@10': col['recall_exp'][has_exp].mean(), 'NDCG^Exp@10': col['ndcg_exp'][has_exp].mean(), 'RepRatio_pred': col['rep_ratio_pred'].mean(), 'RepRatio_truth': col['rep_ratio_truth'].mean(), 'RepBias': col['rep_bias'].mean(), 'n_users': len(rows)}
    s = h['samples']
    health = {'samples': s, 'short_list_rate': h['short_lists'] / s, 'none_slot_rate': h['none_slots'] / h['slots'], 'dup_slot_rate': h['dup_slots'] / max(1, h['valid_slots']), 'unique_items_per_list_mean': h['unique_per_list_sum'] / s, 'global_unique_items': len(global_items), 'catalog_size': len(catalog), 'catalog_coverage': len(global_items & catalog) / len(catalog), 'out_of_catalog_slot_rate': h['out_of_catalog_slots'] / max(1, h['valid_slots']), 'out_of_catalog_slots': h['out_of_catalog_slots'], 'valid_slots': h['valid_slots'], 'flag_mismatch_samples': h['flag_mismatch_samples'], 'aligned_dropped_samples': h['aligned_dropped_samples']}
    return (health, {k: float(v) for k, v in recomputed.items()}, keys, col)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(RUNS))
    ap.add_argument('--models', default='')
    ap.add_argument('--align_targets', action='store_true')
    args = ap.parse_args()
    tag = f'{args.dataset}-aligned' if args.align_targets else args.dataset
    align_index = None
    if args.align_targets:
        with open(PROCESSED[args.dataset] / 'index_content.json') as f:
            align_index = set(json.load(f))
    ev = load_eval_module()
    with open(PROCESSED[args.dataset] / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    user_sessions = {u: s for u, s in user_sessions.items() if len(s) >= MIN_SESSIONS}
    catalog = {t for ss in user_sessions.values() for s in ss for t in s['track_ids']}
    out_dir = ROOT / 'results/audit/pred_health'
    ps_dir = ROOT / 'results/audit/per_sample'
    out_dir.mkdir(parents=True, exist_ok=True)
    ps_dir.mkdir(parents=True, exist_ok=True)
    models = args.models.split(',') if args.models else list(RUNS[args.dataset])
    for model in models:
        run_dir = ROOT / RUNS[args.dataset][model]
        ref_path = run_dir / 'test_metrics_pisa.json'
        if not ref_path.exists():
            ref_path = run_dir / 'test_metrics.json'
        ref = json.load(open(ref_path))
        best = None
        for name in PRED_NAMES:
            p = run_dir / name
            if not p.exists():
                continue
            with open(p, 'rb') as f:
                preds = pickle.load(f)
            health, rec, keys, col = audit_one(preds, user_sessions, catalog, ev, align_index)
            del preds
            diff = max((abs(rec[k] - ref[k]) for k in METRIC_KEYS if k in ref))
            print(f'{tag}/{model}/{name}: max|recomputed-ref|={diff:.2e}')
            if best is None or diff < best['max_abs_diff']:
                best = {'pkl': str(p.relative_to(ROOT)), 'ref': str(ref_path.relative_to(ROOT)), 'max_abs_diff': diff, 'health': health, 'recomputed': rec, 'reference': {k: ref.get(k) for k in METRIC_KEYS}}
                np.savez_compressed(ps_dir / f'{tag}_{model}.npz', keys=np.array(keys), **col)
        with open(out_dir / f'{tag}_{model}.json', 'w') as f:
            json.dump(best, f, indent=2)
        print(json.dumps(best['health'], indent=2))
if __name__ == '__main__':
    main()
