import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_bigram_explore import ROOT, _ds
N_TEST, N_BINS = (10, 5)

def quantile_bins(values):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)))
    return (edges, np.clip(np.searchsorted(edges, values, side='right') - 1, 0, len(edges) - 2))

def c1_stats(rank1, logp1, sel):
    if not sel.any():
        return None
    r = rank1[sel]
    return {'n': int(sel.sum()), 'median_rank': float(np.median(r)), 'hit@1': float((r <= 1).mean()), 'hit@5': float((r <= 5).mean()), 'hit@10': float((r <= 10).mean()), 'mean_prob': float(np.exp(logp1[sel]).mean())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--pred', required=True)
    args = ap.parse_args()
    d = np.load(ROOT / f'results/audit/t06/{args.tag}_code_position.npz', allow_pickle=False)
    keys, tids = (d['sample_ids'], d['target_track_ids'])
    is_rep, logp, rank = (d['is_repeat'], d['logp'].astype(float), d['rank'].astype(int))
    result = {'tag': args.tag, 'n_targets': int(len(tids)), 'n_explore': int((~is_rep).sum())}
    pos = {}
    for name, sel in (('repeat', is_rep), ('explore', ~is_rep)):
        top1 = rank[sel] <= 1
        pos[name] = [{'position': f'c{j + 1}', 'mean_logp': float(logp[sel, j].mean()), 'median_rank': float(np.median(rank[sel, j])), 'top1': float(top1[:, j].mean()), 'top10': float((rank[sel, j] <= 10).mean()), 'cumulative_top1': float(top1[:, :j + 1].all(axis=1).mean())} for j in range(rank.shape[1])]
    result['teacher_forced_by_position'] = pos
    ds = _ds(args.processed_dir, 'test')
    sid_index = ds.sid_index
    hist_by_key = {str(s['user_id']): s.get('history_track_ids', []) for s in ds.samples}
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    pop = Counter((t for s in sessions.values() for sess in s[:max(0, len(s) - N_TEST)] for t in sess['track_ids']))
    del sessions
    cluster_pop = np.zeros(256)
    for t, codes in sid_index.items():
        cluster_pop[int(codes[0])] += pop.get(t, 0)
    exp_idx = np.where(~is_rep)[0]
    c1_true = np.array([int(sid_index[tids[i]][0]) for i in exp_idx])
    hist_count, hist_unique = (np.zeros(len(exp_idx)), np.zeros(len(exp_idx)))
    cache = {}
    for n, i in enumerate(exp_idx):
        k = keys[i]
        if k not in cache:
            h = list(dict.fromkeys(hist_by_key.get(k, [])))
            cache[k] = (Counter((int(sid_index[t][0]) for t in h if t in sid_index)), len(h))
        cnt, n_uniq = cache[k]
        hist_count[n] = cnt.get(c1_true[n], 0)
        hist_unique[n] = n_uniq
    r1, lp1 = (rank[exp_idx, 0], logp[exp_idx, 0])
    strata = {'all': c1_stats(r1, lp1, np.ones(len(exp_idx), bool))}
    edges, b = quantile_bins(np.log1p(cluster_pop[c1_true]))
    strata['cluster_popularity'] = [{'range_playcount': [float(np.expm1(edges[j])), float(np.expm1(edges[j + 1]))], **c1_stats(r1, lp1, b == j)} for j in range(len(edges) - 1)]
    bounds = [(0, 0), (1, 1), (2, 4), (5, 9), (10, 10 ** 9)]
    strata['cluster_count_in_history'] = [{'range': [lo, hi], **(c1_stats(r1, lp1, (hist_count >= lo) & (hist_count <= hi)) or {'n': 0})} for lo, hi in bounds]
    edges, b = quantile_bins(hist_unique)
    strata['history_unique_items'] = [{'range': [float(edges[j]), float(edges[j + 1])], **c1_stats(r1, lp1, b == j)} for j in range(len(edges) - 1)]
    result['explore_c1_strata'] = strata
    with open(ROOT / args.pred, 'rb') as f:
        preds = pickle.load(f)
    depth_counts = {'repeat': np.zeros(5), 'explore': np.zeros(5)}
    rec_sid_cache = {}
    for i in range(len(tids)):
        k = keys[i]
        if k not in preds:
            continue
        if k not in rec_sid_cache:
            rec_sid_cache[k] = [tuple(sid_index[t]) for t in preds[k]['rec_track_ids'][:10] if t is not None and t in sid_index]
        tgt = tuple(sid_index[tids[i]])
        best = 0
        for rs in rec_sid_cache[k]:
            m = 0
            while m < 4 and rs[m] == tgt[m]:
                m += 1
            best = max(best, m)
            if best == 4:
                break
        depth_counts['repeat' if is_rep[i] else 'explore'][best] += 1
    result['decoded_top10_max_shared_prefix'] = {name: {f'{j}_codes': float(c[j] / c.sum()) for j in range(5)} | {'n': int(c.sum())} for name, c in depth_counts.items()}
    result['note'] = 'decoded_top10_max_shared_prefix: longest SID prefix shared between the target and any of the top-10 decoded SIDs; 4_codes means an exact SID match (including colliding items).'
    print(json.dumps(result, indent=2))
    with open(ROOT / f'results/audit/t06/{args.tag}_summary.json', 'w') as f:
        json.dump(result, f, indent=2)
if __name__ == '__main__':
    main()
