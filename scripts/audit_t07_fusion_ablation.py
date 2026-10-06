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
from timesafe_cooc import time_safe_stream
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
TOP_K, N_TEST, N_VALID = (10, 10, 5)
RRF_C = 60
METRIC_KEYS = ['Recall@10', 'NDCG@10', 'Recall^Rep@10', 'NDCG^Rep@10', 'Recall^Exp@10', 'NDCG^Exp@10', 'RepRatio_pred', 'RepBias']

def gate_feat(h):
    n = len(h)
    if n == 0:
        return [0.0, 0.0, 0.0]
    seen, rep_recent = (set(), 0)
    for i, t in enumerate(h):
        if i >= n - 10 and t in seen:
            rep_recent += 1
        seen.add(t)
    return [len(set(h)) / n, float(np.log1p(n)), rep_recent / min(10, n)]

def repeat_scores(hist, method, tiger_lp):
    if method == 'tiger':
        return dict(tiger_lp)
    n = len(hist)
    sc = defaultdict(float)
    if method == 'recency':
        for i, t in enumerate(hist):
            sc[t] = max(sc[t], (i + 1) / max(n, 1))
    else:
        for i, t in enumerate(hist):
            sc[t] += (n - i) ** (-0.5)
    return dict(sc)

def explore_list(hist, hset, table, pop, pop_common, k, n_cand):
    sc = score_items(hist, table, k, 1.0)
    top = heapq.nlargest(n_cand, ((v, pop.get(t, 0), t) for t, v in sc.items() if t not in hset))
    items, scores = ([t for _, _, t in top], [v for v, _, _ in top])
    for t in pop_common:
        if len(items) >= n_cand:
            break
        if t not in hset and t not in sc:
            items.append(t)
            scores.append(0.0)
    return (items, np.array(scores, dtype=float))

def load_sasrec(tag, split):
    p = ROOT / f'results/audit/t07/sasrec_scores_{tag}_{split}.npz'
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    vocab = d['vocab']
    return {str(k): (vocab[items], scores.astype(float)) for k, items, scores in zip(d['sample_ids'], d['top_items'], d['top_scores'])}

def build_split(args, split):
    ds = _ds(args.processed_dir, split)
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    with open(ROOT / args.tiger_scores_dir / f'tiger_repeat_scores_{split}.pkl', 'rb') as f:
        tiger_lp = pickle.load(f)
    sasrec = load_sasrec(args.tag, split)
    recs = []
    for si, s, tbls, pop, pop_common in time_safe_stream(ds.samples, sessions, split, [args.window]):
        table = tbls[args.window]
        key = str(s['user_id'])
        hist = s.get('history_track_ids', [])
        if not hist:
            continue
        hset = s['user_history_set']
        exp_items, exp_sc = explore_list(hist, hset, table, pop, pop_common, 10, args.n_cand)
        prev_items, _ = explore_list(hist, hset, table, pop, pop_common, 1, TOP_K)
        rep = {m: repeat_scores(hist, m, tiger_lp.get(s['user_id'], tiger_lp.get(key, {}))) for m in ('tiger', 'actr_proxy', 'recency')}
        rec = {'key': key, 'targets': s['target_track_ids'], 'flags': s['is_repeat_flags'], 'hset': hset, 'exp_items': exp_items, 'exp_sc': exp_sc, 'prev_items': prev_items, 'rep': {m: (list(d.keys()), np.array(list(d.values()), dtype=float)) for m, d in rep.items()}, 'gate': gate_feat(hist), 'hist': hist}
        if sasrec is not None and key in sasrec:
            items, scores = sasrec[key]
            in_h = np.array([t in hset for t in items])
            rec['sasrec'] = (list(items[in_h]), list(items[~in_h]))
        recs.append((si, rec))
    return [r for _, r in sorted(recs, key=lambda x: x[0])]

def evaluate(recs, lists):
    preds = {r['key']: {'rec_track_ids': lists[r['key']], 'target_track_ids': r['targets'], 'is_repeat_flags': r['flags'], 'user_history_set': r['hset']} for r in recs if r['key'] in lists}
    m = compute_repeat_explore_metrics(preds)
    return {k: float(m[k]) for k in METRIC_KEYS}

def quota(rep_items, exp_items, k_rep):
    out = list(rep_items[:k_rep])
    for t in exp_items:
        if len(out) >= TOP_K:
            break
        if t not in out:
            out.append(t)
    for t in rep_items[k_rep:]:
        if len(out) >= TOP_K:
            break
        if t not in out:
            out.append(t)
    return out[:TOP_K]

def ranked(items, scores):
    order = np.argsort(-scores, kind='stable')
    return [items[i] for i in order]

def run_grid(recs, calib, args):
    iso_r, iso_e, gate = calib
    for r in recs:
        r['p_exp'] = iso_e.predict(r['exp_sc']) if len(r['exp_sc']) else np.array([])
        r['p_rep'] = {m: iso_r[m].predict(sc) if len(sc) else np.array([]) for m, (_, sc) in r['rep'].items()}
        r['p_hat'] = float(gate.predict_proba([r['gate']])[0, 1])
    out = defaultdict(list)
    f1_lists = {}
    out['cooc_only'].append({**evaluate(recs, {r['key']: r['exp_items'][:TOP_K] for r in recs})})
    out['cooc_prev_item'].append({**evaluate(recs, {r['key']: r['prev_items'][:TOP_K] for r in recs})})
    for ranker in ('tiger', 'actr_proxy', 'recency'):
        lists = {r['key']: ranked(*r['rep'][ranker])[:TOP_K] for r in recs}
        out[f'repeat_only/{ranker}'].append({**evaluate(recs, lists)})
        if args.dump_per_sample and args.split_now == 'test':
            dump_per_sample(recs, lists, f'{args.tag}_{PS_NAME[ranker]}')
    M0s = [float(x) for x in args.M0_list.split(',')]
    betas = [float(x) for x in args.beta_list.split(',')]
    for ranker in ('tiger', 'actr_proxy', 'recency'):
        for M0 in M0s:
            for beta in betas:
                lists = {}
                for r in recs:
                    items_r, _ = r['rep'][ranker]
                    mult = M0 * (r['p_hat'] / max(1e-06, 1 - r['p_hat'])) ** beta
                    items = items_r + r['exp_items']
                    scores = np.concatenate([mult * r['p_rep'][ranker], r['p_exp']])
                    top = np.argsort(-scores, kind='stable')[:TOP_K]
                    lists[r['key']] = [items[i] for i in top]
                row = {'M0': M0, 'beta': beta, **evaluate(recs, lists)}
                out[f'gated_calib/{ranker}'].append(row)
                if beta == 0.0 and ranker == 'tiger':
                    out['fixed_calib/tiger'].append(row)
                if ranker == 'tiger' and getattr(args, 'dump_f1', False) and (args.split_now == 'test'):
                    f1_lists[M0, beta] = lists
    for lam in [x / 10 for x in range(1, 10)]:
        lists = {}
        for r in recs:
            sc = defaultdict(float)
            for i, t in enumerate(ranked(*r['rep']['tiger'])[:20]):
                sc[t] += lam / (RRF_C + i + 1)
            for i, t in enumerate(r['exp_items'][:20]):
                sc[t] += (1 - lam) / (RRF_C + i + 1)
            lists[r['key']] = [t for t, _ in sorted(sc.items(), key=lambda x: -x[1])[:TOP_K]]
        out['uncalib_rrf/tiger'].append({'lambda': lam, **evaluate(recs, lists)})
    for ranker in ('recency', 'tiger'):
        for k_rep in range(TOP_K + 1):
            lists = {r['key']: quota(ranked(*r['rep'][ranker]), r['exp_items'], k_rep) for r in recs}
            out[f'quota/{ranker}'].append({'k_rep': k_rep, **evaluate(recs, lists)})
    if any(('sasrec' in r for r in recs)):
        sub = [r for r in recs if 'sasrec' in r]
        for k_rep in range(TOP_K + 1):
            lists = {r['key']: quota(r['sasrec'][0], r['sasrec'][1], k_rep) for r in sub}
            out['quota/sasrec'].append({'k_rep': k_rep, 'n_samples': len(sub), **evaluate(sub, lists)})
    run_grid.f1_lists = f1_lists
    return out
PS_NAME = {'tiger': 'HistTIGER', 'actr_proxy': 'ACTR', 'recency': 'Recency'}
PS_KEYS = ['recall', 'ndcg', 'recall_rep', 'ndcg_rep', 'recall_exp', 'ndcg_exp', 'rep_ratio_pred', 'rep_ratio_truth', 'rep_bias', 'has_repeat_target', 'has_explore_target']

def dump_per_sample(recs, lists, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location('repeat_explore_eval', ROOT / 'eval/repeat_explore_eval.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rows, keys = ([], [])
    for r in recs:
        m = ev.evaluate_user(lists[r['key']], r['targets'], r['flags'], k=TOP_K, user_history_set=r['hset'])
        rows.append([float(m[k]) for k in PS_KEYS])
        keys.append(r['key'])
    arr = np.array(rows)
    out_dir = ROOT / 'results/audit/per_sample'
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f'{name}.npz', keys=np.array(keys), **{k: arr[:, j] for j, k in enumerate(PS_KEYS)})
    print(f'wrote per_sample/{name}.npz ({len(keys)} samples)')

def top10_overlap(recs, args):
    with open(ROOT / args.tiger_pred, 'rb') as f:
        preds = pickle.load(f)
    out = {}
    for ranker in ('tiger', 'actr_proxy', 'recency'):
        ov, ja, n = (0.0, 0.0, 0)
        for r in recs:
            p = preds.get(r['key'])
            if p is None:
                continue
            a = {t for t in list(p['rec_track_ids'])[:TOP_K] if t is not None}
            b = set(ranked(*r['rep'][ranker])[:TOP_K])
            if not a or not b:
                continue
            inter = len(a & b)
            ov += inter / TOP_K
            ja += inter / len(a | b)
            n += 1
        out[ranker] = {'overlap_at_10': ov / n, 'jaccard': ja / n, 'n_samples': n}
    return out

def select(rows, bound=0.05):
    ok = [i for i, r in enumerate(rows) if abs(r['RepBias']) <= bound]
    if ok:
        return max(ok, key=lambda i: rows[i]['Recall@10'])
    return min(range(len(rows)), key=lambda i: abs(rows[i]['RepBias']))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--tiger_scores_dir', default='results/diag_bigram_explore')
    ap.add_argument('--valid_table', choices=['trunc_v', 'trunc'], default='trunc_v')
    ap.add_argument('--n_cand', type=int, default=50)
    ap.add_argument('--M0_list', default='0.02,0.04,0.07,0.1,0.15,0.25,0.4')
    ap.add_argument('--beta_list', default='0.0,0.5,1.0,1.5')
    ap.add_argument('--dump_per_sample', action='store_true')
    ap.add_argument('--dump_f1', action='store_true')
    ap.add_argument('--tiger_pred', default=None)
    args = ap.parse_args()
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    valid = build_split(args, 'valid')
    xr, yr, xe, ye, gx, gy = (defaultdict(list), defaultdict(list), [], [], [], [])
    for r in valid:
        rep_t = {t for t, f in zip(r['targets'], r['flags']) if f}
        exp_t = {t for t, f in zip(r['targets'], r['flags']) if not f}
        for m, (items, sc) in r['rep'].items():
            xr[m].extend(sc.tolist())
            yr[m].extend((int(t in rep_t) for t in items))
        xe.extend(r['exp_sc'].tolist())
        ye.extend((int(t in exp_t) for t in r['exp_items']))
        for f in r['flags']:
            gx.append(r['gate'])
            gy.append(int(f))
    iso_r = {m: IsotonicRegression(out_of_bounds='clip').fit(xr[m], yr[m]) for m in xr}
    iso_e = IsotonicRegression(out_of_bounds='clip').fit(xe, ye)
    gate = LogisticRegression(max_iter=1000).fit(gx, gy)
    calib = (iso_r, iso_e, gate)
    args.split_now = 'valid'
    grids = {'valid': run_grid(valid, calib, args)}
    del valid
    test = build_split(args, 'test')
    args.split_now = 'test'
    grids['test'] = run_grid(test, calib, args)
    overlap = top10_overlap(test, args) if args.tiger_pred else None
    f1_lists = run_grid.f1_lists
    if args.dump_f1:
        rows_v = grids['valid']['gated_calib/tiger']
        iv = select(rows_v)
        key = (rows_v[iv]['M0'], rows_v[iv]['beta'])
        dump_per_sample(test, f1_lists[key], f'{args.tag}_FusionF1')
        print('F1 dumped at', key)
    del test
    summary = {}
    for fam, vrows in grids['valid'].items():
        trows = grids['test'][fam]
        iv, it = (select(vrows), select(trows))
        cfg = {k: v for k, v in vrows[iv].items() if k not in METRIC_KEYS}
        summary[fam] = {'config_selected_on_valid': cfg, 'valid': {k: vrows[iv][k] for k in METRIC_KEYS}, 'test_at_valid_selection': {k: trows[iv][k] for k in METRIC_KEYS}, 'config_selected_on_test': {k: v for k, v in trows[it].items() if k not in METRIC_KEYS}, 'test_at_test_selection': {k: trows[it][k] for k in METRIC_KEYS}}
    result = {'tag': args.tag, 'window': args.window, 'valid_table': args.valid_table, 'selection_rule': 'max Recall@10 s.t. |RepBias|<=0.05 (else min |RepBias|)', 'top10_overlap_with_tiger': overlap, 'summary': summary, 'grids': grids}
    out_dir = ROOT / 'results/audit/t07'
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = '' if args.valid_table == 'trunc_v' else '_legacy_valid_table'
    with open(out_dir / f'{args.tag}_fusion_ablation{suffix}.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2))
if __name__ == '__main__':
    main()
