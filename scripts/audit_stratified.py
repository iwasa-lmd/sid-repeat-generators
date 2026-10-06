import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pred_health import MIN_SESSIONS, N_TEST, PROCESSED, RUNS
N_VALID, L_HISTORY, N_BINS = (5, 20, 5)

def sample_features(user_sessions, sid_items):
    feats, exp_targets = ({}, {})
    for uid, sessions in user_sessions.items():
        n = len(sessions)
        seen, rep_cnt, lens, uniq_before = (set(), [], [], [])
        for j, s in enumerate(sessions):
            uniq_before.append(len(seen))
            rep_cnt.append(sum((t in seen for t in s['track_ids'])))
            lens.append(len(s['track_ids']))
            if j >= n - N_TEST:
                targets = [t for t in s['track_ids'] if t in sid_items][:10]
                exp_targets[f'{uid}@{j - (n - N_TEST)}'] = [t for t in targets if t not in seen]
            seen.update(s['track_ids'])
        rep_cnt, lens = (np.array(rep_cnt), np.array(lens))
        for i in range(N_TEST):
            t = n - N_TEST + i
            lo = max(0, t - L_HISTORY)
            denom = lens[lo:t].sum()
            feats[f'{uid}@{i}'] = (rep_cnt[lo:t].sum() / denom if denom else 0.0, uniq_before[t])
    return (feats, exp_targets)

def quantile_bins(values, n_bins=N_BINS):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    return (edges, np.clip(np.searchsorted(edges, values, side='right') - 1, 0, len(edges) - 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--models', default='TIGER,SASRec')
    ap.add_argument('--npz_tag', default='')
    args = ap.parse_args()
    models = args.models.split(',')
    npz_tag = args.npz_tag or args.dataset
    with open(PROCESSED[args.dataset] / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    user_sessions = {u: s for u, s in user_sessions.items() if len(s) >= MIN_SESSIONS}
    with open(PROCESSED[args.dataset] / 'index_content.json') as f:
        sid_items = set(json.load(f))
    feats, exp_targets = sample_features(user_sessions, sid_items)
    train_pop = Counter((t for ss in user_sessions.values() for s in ss[:len(ss) - N_TEST - N_VALID] for t in s['track_ids']))
    del user_sessions
    npz = {m: np.load(ROOT / f'results/audit/per_sample/{npz_tag}_{m}.npz') for m in models}
    order = sorted(set.intersection(*(set(d['keys'].tolist()) for d in npz.values())))
    X = np.array([feats[k] for k in order])
    result = {'dataset': args.dataset, 'n_samples': len(order), 'sample_strata': {}}
    for fi, fname in enumerate(['hist_repeat_rate', 'hist_unique']):
        edges, b = quantile_bins(X[:, fi])
        strata = []
        for j in range(len(edges) - 1):
            sel = b == j
            row = {'range': [float(edges[j]), float(edges[j + 1])], 'n_samples': int(sel.sum())}
            for m, d in npz.items():
                pos = {k: i for i, k in enumerate(d['keys'])}
                p = np.array([pos[k] for k in order])[sel]
                has_exp = d['has_explore_target'][p] > 0
                row[m] = {'Recall@10': float(d['recall'][p].mean()), 'Recall^Exp@10': float(d['recall_exp'][p][has_exp].mean()) if has_exp.any() else None, 'RepBias': float(d['rep_bias'][p].mean()), 'RepRatio_truth': float(d['rep_ratio_truth'][p].mean()), 'n_explore_samples': int(has_exp.sum())}
            strata.append(row)
        result['sample_strata'][fname] = strata
    ref_targets = [(k, t) for k in order for t in exp_targets.get(k, [])]
    hits = {}
    for m in models:
        run = ROOT / RUNS[args.dataset][m] / 'test_predictions.pkl'
        with open(run, 'rb') as f:
            preds = pickle.load(f)
        rec_sets = {k: {r for r in list(preds[k]['rec_track_ids'])[:10] if r is not None} for k in order}
        del preds
        hits[m] = [t in rec_sets[k] for k, t in ref_targets]
    pops = np.array([train_pop.get(t, 0) for _, t in ref_targets])
    result['explore_target_population'] = f'SID-available explore targets on common samples ({len(ref_targets)})'
    cold = pops == 0
    edges, b = quantile_bins(np.log1p(pops[~cold]))
    strata = [{'range_playcount': [0, 0], 'n_targets': int(cold.sum()), **{m: float(np.mean(np.array(hits[m])[cold])) if cold.any() else None for m in models}}]
    warm_idx = np.where(~cold)[0]
    for j in range(len(edges) - 1):
        sel = warm_idx[b == j]
        strata.append({'range_playcount': [float(np.expm1(edges[j])), float(np.expm1(edges[j + 1]))], 'n_targets': int(len(sel)), **{m: float(np.mean(np.array(hits[m])[sel])) for m in models}})
    result['explore_target_popularity'] = strata
    print(json.dumps(result, indent=2))
    with open(ROOT / f'results/audit/stratified_{args.dataset}.json', 'w') as f:
        json.dump(result, f, indent=2)
if __name__ == '__main__':
    main()
