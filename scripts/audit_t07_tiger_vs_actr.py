import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_t07_fusion_ablation import ROOT, TOP_K, build_split, ranked
from audit_pred_health import MIN_SESSIONS, PROCESSED, load_eval_module
from audit_stratified import sample_features
RANKERS = ('tiger', 'actr_proxy')

def fit_calibration(valid):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    xr, yr, xe, ye, gx, gy = (defaultdict(list), defaultdict(list), [], [], [], [])
    for r in valid:
        rep_t = {t for t, f in zip(r['targets'], r['flags']) if f}
        exp_t = {t for t, f in zip(r['targets'], r['flags']) if not f}
        for m in RANKERS:
            items, sc = r['rep'][m]
            xr[m].extend(sc.tolist())
            yr[m].extend((int(t in rep_t) for t in items))
        xe.extend(r['exp_sc'].tolist())
        ye.extend((int(t in exp_t) for t in r['exp_items']))
        for f in r['flags']:
            gx.append(r['gate'])
            gy.append(int(f))
    iso_r = {m: IsotonicRegression(out_of_bounds='clip').fit(xr[m], yr[m]) for m in RANKERS}
    iso_e = IsotonicRegression(out_of_bounds='clip').fit(xe, ye)
    gate = LogisticRegression(max_iter=1000).fit(gx, gy)
    return (iso_r, iso_e, gate)

def fused(r, ranker, calib, M0, beta):
    iso_r, iso_e, gate = calib
    items_r, sc_r = r['rep'][ranker]
    p_hat = float(gate.predict_proba([r['gate']])[0, 1])
    mult = M0 * (p_hat / max(1e-06, 1 - p_hat)) ** beta
    p_rep = iso_r[ranker].predict(sc_r) if len(sc_r) else np.array([])
    p_exp = iso_e.predict(r['exp_sc']) if len(r['exp_sc']) else np.array([])
    items = items_r + r['exp_items']
    scores = np.concatenate([mult * p_rep, p_exp])
    return [items[i] for i in np.argsort(-scores, kind='stable')[:TOP_K]]

def cluster_ci(users, diff, weight, n_boot, rng):
    uniq, inv = np.unique(users, return_inverse=True)
    num = np.bincount(inv, weights=diff * weight, minlength=len(uniq))
    den = np.bincount(inv, weights=weight, minlength=len(uniq))
    if den.sum() == 0:
        return None
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
    boot = counts @ num / np.maximum(counts @ den, 1e-12)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'point': float(num.sum() / den.sum()), 'ci95': [float(lo), float(hi)], 'n_samples': int((weight > 0).sum()), 'n_users': int((den > 0).sum())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--tiger_scores_dir', default='results/diag_bigram_explore')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--ablation_json', default=None)
    ap.add_argument('--out_suffix', default='')
    args = ap.parse_args()
    args.valid_table, args.n_cand = ('trunc_v', 50)
    summary = json.load(open(ROOT / (args.ablation_json or f'results/audit/t07/{args.tag}_fusion_ablation.json')))['summary']
    cfg = {m: summary[f'gated_calib/{m}']['config_selected_on_valid'] for m in RANKERS}
    calib = fit_calibration(build_split(args, 'valid'))
    test = build_split(args, 'test')
    dataset = args.tag
    with open(PROCESSED[dataset] / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    sessions = {u: s for u, s in sessions.items() if len(s) >= MIN_SESSIONS}
    with open(PROCESSED[dataset] / 'index_content.json') as f:
        sid_items = set(json.load(f))
    feats, _ = sample_features(sessions, sid_items)
    del sessions
    ev = load_eval_module()
    rows = defaultdict(list)
    target_rows = []
    for r in test:
        m = {}
        for rk in RANKERS:
            fl = fused(r, rk, calib, cfg[rk]['M0'], cfg[rk]['beta'])
            rl = ranked(*r['rep'][rk])[:TOP_K]
            m[rk] = (ev.evaluate_user(fl, r['targets'], r['flags'], k=TOP_K, user_history_set=r['hset']), ev.evaluate_user(rl, r['targets'], r['flags'], k=TOP_K, user_history_set=r['hset']), rl)
        hist = r['hist']
        cnt = Counter(hist)
        rows['user'].append(r['key'].split('@')[0])
        rows['fusion_diff'].append(m['tiger'][0]['recall'] - m['actr_proxy'][0]['recall'])
        rows['repeat_diff'].append(m['tiger'][1]['recall_rep'] - m['actr_proxy'][1]['recall_rep'])
        rows['has_rep'].append(float(m['tiger'][1]['has_repeat_target']))
        rows['fusion_tiger'].append(m['tiger'][0]['recall'])
        rows['fusion_actr'].append(m['actr_proxy'][0]['recall'])
        rr, hu = feats.get(r['key'], (np.nan, np.nan))
        rows['hist_repeat_rate'].append(rr)
        rows['hist_unique'].append(hu)
        rows['top10_share'].append(sum((c for _, c in cnt.most_common(10))) / max(1, len(hist)))
        last_pos = {t: len(hist) - i for i, t in enumerate(hist)}
        tiger_top, actr_top = (set(m['tiger'][2]), set(m['actr_proxy'][2]))
        for t, fl in zip(r['targets'], r['flags']):
            if fl:
                target_rows.append((cnt.get(t, 0), last_pos.get(t, 10 ** 6), t in tiger_top, t in actr_top))
    arr = {k: np.array(v) if k != 'user' else np.array(v) for k, v in rows.items()}
    rng = np.random.default_rng(0)
    ones = np.ones(len(arr['user']))
    result = {'tag': args.tag, 'configs': cfg, 'n_samples': len(arr['user']), 'overall': {'fusion_R@10_diff': cluster_ci(arr['user'], arr['fusion_diff'], ones, args.n_boot, rng), 'repeat_only_R^Rep@10_diff': cluster_ci(arr['user'], arr['repeat_diff'], arr['has_rep'], args.n_boot, rng), 'fusion_R@10_tiger': float(arr['fusion_tiger'].mean()), 'fusion_R@10_actr': float(arr['fusion_actr'].mean())}, 'strata': {}}
    for name in ('hist_repeat_rate', 'hist_unique', 'top10_share'):
        v = arr[name]
        ok = ~np.isnan(v)
        edges = np.unique(np.quantile(v[ok], np.linspace(0, 1, 6)))
        b = np.clip(np.searchsorted(edges, v, side='right') - 1, 0, len(edges) - 2)
        bins = []
        for j in range(len(edges) - 1):
            sel = ok & (b == j)
            bins.append({'range': [float(edges[j]), float(edges[j + 1])], 'fusion_R@10_diff': cluster_ci(arr['user'][sel], arr['fusion_diff'][sel], ones[sel], args.n_boot, rng), 'repeat_only_R^Rep@10_diff': cluster_ci(arr['user'][sel], arr['repeat_diff'][sel], arr['has_rep'][sel], args.n_boot, rng)})
        result['strata'][name] = bins
    t = np.array(target_rows, dtype=float)
    freq_bins = [(0, 0), (1, 1), (2, 4), (5, 10 ** 6)]
    pos_bins = [(1, 10), (11, 50), (51, 200), (201, 10 ** 7)]
    result['repeat_target_level'] = {'by_window_count': [{'range': [lo, hi], 'n': int(((t[:, 0] >= lo) & (t[:, 0] <= hi)).sum()), 'tiger_hit@10': float(t[(t[:, 0] >= lo) & (t[:, 0] <= hi), 2].mean()), 'actr_hit@10': float(t[(t[:, 0] >= lo) & (t[:, 0] <= hi), 3].mean())} for lo, hi in freq_bins if ((t[:, 0] >= lo) & (t[:, 0] <= hi)).any()], 'by_last_position_from_end': [{'range': [lo, hi], 'n': int(((t[:, 1] >= lo) & (t[:, 1] <= hi)).sum()), 'tiger_hit@10': float(t[(t[:, 1] >= lo) & (t[:, 1] <= hi), 2].mean()), 'actr_hit@10': float(t[(t[:, 1] >= lo) & (t[:, 1] <= hi), 3].mean())} for lo, hi in pos_bins if ((t[:, 1] >= lo) & (t[:, 1] <= hi)).any()], 'note': 'Positions of 201 or more include items outside the input window; descriptive only.'}
    print(json.dumps(result, indent=2))
    with open(ROOT / f'results/audit/t07/{args.tag}_tiger_vs_actr{args.out_suffix}.json', 'w') as f:
        json.dump(result, f, indent=2)
if __name__ == '__main__':
    main()
