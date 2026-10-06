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
from audit_t07_fusion_ablation import METRIC_KEYS, N_TEST, N_VALID, TOP_K, evaluate, gate_feat, load_sasrec, repeat_scores, select
ALPHAS = (0.25, 0.5, 0.75, 1.0)
HYBRID_WS = (0.25, 0.5, 0.75)

def top_by(scores, pop, hset, pop_common, n):
    top = heapq.nlargest(n, ((v, pop.get(t, 0), t) for t, v in scores.items() if t not in hset))
    items, sc = ([t for _, _, t in top], [v for v, _, _ in top])
    for t in pop_common:
        if len(items) >= n:
            break
        if t not in hset and t not in scores:
            items.append(t)
            sc.append(0.0)
    return (items, np.array(sc, dtype=float))

def rank_norm(items):
    n = len(items)
    return {t: 1.0 - i / n for i, t in enumerate(items)}

def build_split(args, split):
    ds = _ds(args.processed_dir, split)
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    with open(ROOT / args.tiger_scores_dir / f'tiger_repeat_scores_{split}.pkl', 'rb') as f:
        tiger_lp = pickle.load(f)
    sasrec = load_sasrec(args.tag, split)
    n = args.n_cand
    recs = []
    for si, s, tbls, pop, pop_common in time_safe_stream(ds.samples, sessions, split, [args.window, args.alt_window]):
        table, table_alt = (tbls[args.window], tbls[args.alt_window])
        key = str(s['user_id'])
        hist = s.get('history_track_ids', [])
        if not hist:
            continue
        hset = s['user_history_set']
        sc = score_items(hist, table, 10, 1.0)
        experts = {'cooc': top_by(sc, pop, hset, pop_common, n), 'cooc_altW': top_by(score_items(hist, table_alt, 10, 1.0), pop, hset, pop_common, n)}
        for a in ALPHAS:
            experts[f'lift_a{a}'] = top_by({t: v / (pop.get(t, 0) + 1) ** a for t, v in sc.items()}, pop, hset, pop_common, n)
        if sasrec is not None and key in sasrec:
            items, scores = sasrec[key]
            keep = [(t, v) for t, v in zip(items, scores) if t not in hset]
            s_items = [t for t, _ in keep]
            experts['sasrec'] = (s_items[:n], np.array([v for _, v in keep[:n]], dtype=float))
            c_rn, s_rn = (rank_norm(top_by(sc, pop, hset, pop_common, 200)[0]), rank_norm(s_items))
            union = set(c_rn) | set(s_rn)
            for w in HYBRID_WS:
                mix = {t: w * s_rn.get(t, 0.0) + (1 - w) * c_rn.get(t, 0.0) for t in union}
                experts[f'hybrid_w{w}'] = top_by(mix, pop, hset, pop_common, n)
        anchors = hist[-10:]
        exp_t = [t for t, f in zip(s['target_track_ids'], s['is_repeat_flags']) if not f]
        rep = repeat_scores(hist, 'tiger', tiger_lp.get(s['user_id'], tiger_lp.get(key, {})))
        recs.append((si, {'key': key, 'targets': s['target_track_ids'], 'flags': s['is_repeat_flags'], 'hset': hset, 'experts': experts, 'rep': (list(rep.keys()), np.array(list(rep.values()), dtype=float)), 'gate': gate_feat(hist), 'rep_truth': float(np.mean(s['is_repeat_flags'])) if s['is_repeat_flags'] else 0.0, 'exp_meta': [(t, pop.get(t, 0), len(hset), max((table.get(a, {}).get(t, 0) for a in anchors), default=0)) for t in exp_t]}))
    return [r for _, r in sorted(recs, key=lambda x: x[0])]

def fit_calibration(valid, expert_names):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    xr, yr, gx, gy = ([], [], [], [])
    xe, ye = (defaultdict(list), defaultdict(list))
    for r in valid:
        rep_t = {t for t, f in zip(r['targets'], r['flags']) if f}
        exp_t = {t for t, f in zip(r['targets'], r['flags']) if not f}
        xr.extend(r['rep'][1].tolist())
        yr.extend((int(t in rep_t) for t in r['rep'][0]))
        for name in expert_names:
            if name in r['experts']:
                items, sc = r['experts'][name]
                xe[name].extend(sc.tolist())
                ye[name].extend((int(t in exp_t) for t in items))
        for f in r['flags']:
            gx.append(r['gate'])
            gy.append(int(f))
    iso_r = IsotonicRegression(out_of_bounds='clip').fit(xr, yr)
    iso_e = {k: IsotonicRegression(out_of_bounds='clip').fit(xe[k], ye[k]) for k in xe}
    gate = LogisticRegression(max_iter=1000).fit(gx, gy)
    return (iso_r, iso_e, gate)

def fused_lists(recs, name, calib, M0, beta, oracle_gate=False):
    iso_r, iso_e, gate = calib
    lists = {}
    for r in recs:
        if name not in r['experts']:
            continue
        if 'p_rep' not in r:
            r['p_rep'] = iso_r.predict(r['rep'][1]) if len(r['rep'][1]) else np.array([])
            r['p_hat'] = float(gate.predict_proba([r['gate']])[0, 1])
        pe_key = f'p_exp/{name}'
        if pe_key not in r:
            sc = r['experts'][name][1]
            r[pe_key] = iso_e[name].predict(sc) if len(sc) else np.array([])
        p = min(0.98, max(0.02, r['rep_truth'])) if oracle_gate else r['p_hat']
        mult = M0 * (p / (1 - p)) ** beta
        items = r['rep'][0] + r['experts'][name][0]
        scores = np.concatenate([mult * r['p_rep'], r[pe_key]])
        lists[r['key']] = [items[i] for i in np.argsort(-scores, kind='stable')[:TOP_K]]
    return lists

def strata_hits(recs, name):
    rows = []
    for r in recs:
        if name not in r['experts']:
            continue
        top = set(r['experts'][name][0][:TOP_K])
        rows.extend(((m, m[0] in top) for m in r['exp_meta']))
    pops = np.array([m[1] for m, _ in rows])
    hlen = np.array([m[2] for m, _ in rows])
    trans = np.array([m[3] for m, _ in rows])
    hit = np.array([h for _, h in rows], dtype=float)

    def quint(v):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 6)))
        b = np.clip(np.searchsorted(edges, v, side='right') - 1, 0, len(edges) - 2)
        return [{'range': [float(edges[j]), float(edges[j + 1])], 'n': int((b == j).sum()), 'hit@10': float(hit[b == j].mean())} for j in range(len(edges) - 1)]
    tb = [(0, 0), (1, 1), (2, 4), (5, 19), (20, 10 ** 12)]
    return {'target_popularity': quint(np.log1p(pops)), 'history_unique_items': quint(hlen), 'transition_count_with_anchors': [{'range': [lo, hi], 'n': int(((trans >= lo) & (trans <= hi)).sum()), 'hit@10': float(hit[(trans >= lo) & (trans <= hi)].mean()) if ((trans >= lo) & (trans <= hi)).any() else None} for lo, hi in tb]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--alt_window', type=int, required=True)
    ap.add_argument('--tiger_scores_dir', required=True)
    ap.add_argument('--n_cand', type=int, default=50)
    ap.add_argument('--M0_list', default='0.02,0.04,0.07,0.1,0.15,0.25,0.4')
    ap.add_argument('--beta_list', default='0.0,0.5,1.0,1.5')
    args = ap.parse_args()
    splits = {sp: build_split(args, sp) for sp in ('valid', 'test')}
    names = sorted({k for r in splits['valid'] for k in r['experts']})
    calib = fit_calibration(splits['valid'], names)
    result = {'tag': args.tag, 'window': args.window, 'alt_window': args.alt_window, 'experts': {}}
    for name in names:
        entry = {}
        for sp, recs in splits.items():
            has = [r for r in recs if name in r['experts']]
            n_exp = sum((len(r['exp_meta']) for r in has))
            cov = sum((t in set(r['experts'][name][0]) for r in has for t, *_ in r['exp_meta']))
            entry[sp] = {'candidate_coverage@n_cand': cov / max(1, n_exp), 'explore_only': evaluate(has, {r['key']: r['experts'][name][0][:TOP_K] for r in has})}
        result['experts'][name] = entry
    best_explore = max(names, key=lambda k: result['experts'][k]['valid']['explore_only']['Recall^Exp@10'])
    result['best_explore_expert_on_valid'] = best_explore
    M0s = [float(x) for x in args.M0_list.split(',')]
    betas = [float(x) for x in args.beta_list.split(',')]
    fusion = {}
    for name in dict.fromkeys(['cooc', best_explore, 'sasrec', 'hybrid_w0.5']):
        if name not in names:
            continue
        grid = {sp: [{'M0': M0, 'beta': b, **evaluate(recs, fused_lists(recs, name, calib, M0, b))} for M0 in M0s for b in betas] for sp, recs in splits.items()}
        iv = select(grid['valid'])
        cfg = {'M0': grid['valid'][iv]['M0'], 'beta': grid['valid'][iv]['beta']}
        oracle = evaluate(splits['test'], fused_lists(splits['test'], name, calib, cfg['M0'], cfg['beta'], oracle_gate=True))
        fusion[name] = {'config_selected_on_valid': cfg, 'valid': {k: grid['valid'][iv][k] for k in METRIC_KEYS}, 'test_at_valid_selection': {k: grid['test'][iv][k] for k in METRIC_KEYS}, 'test_oracle_gate_same_config': oracle, 'grids': grid}
    result['fusion'] = fusion
    result['test_strata_explore_only'] = {n: strata_hits(splits['test'], n) for n in dict.fromkeys(['cooc', 'sasrec', best_explore]) if n in names}
    out_dir = ROOT / 'results/audit/t08'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f'{args.tag}_explore_expert.json', 'w') as f:
        json.dump(result, f, indent=2)
    printable = {k: v for k, v in result.items() if k != 'fusion'}
    printable['fusion'] = {k: {kk: vv for kk, vv in v.items() if kk != 'grids'} for k, v in fusion.items()}
    print(json.dumps(printable, indent=2))
if __name__ == '__main__':
    main()
