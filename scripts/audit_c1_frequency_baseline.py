import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
N_TEST, K_TARGET, L_HISTORY, MIN_SESSIONS, TOPK = (10, 10, 20, 50, 10)
PROCESSED = {'music4all': 'processed', 'yambda': 'processed/yambda'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='music4all')
    args = ap.parse_args()
    root = ROOT / PROCESSED[args.tag]
    with open(root / 'index_content.json') as f:
        index = json.load(f)
    c1_of = {t: sid[0] for t, sid in index.items()}
    with open(root / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    npz = np.load(ROOT / f'results/audit/t06/{args.tag}_code_position.npz', allow_pickle=True)
    c1_prob = npz['c1_prob'].astype(np.float32)
    prob_of = {k: i for i, k in enumerate(npz['c1_sample_ids'])}
    cnt = defaultdict(int)
    spearman, n_rho = (0.0, 0)
    for uid, sessions in user_sessions.items():
        n = len(sessions)
        if n < MIN_SESSIONS:
            continue
        for i in range(N_TEST):
            ti = n - N_TEST + i
            key = f'{uid}@{i}'
            hist = [t for s in sessions[max(0, ti - L_HISTORY):ti] for t in s['track_ids']]
            hist_c1 = Counter((c1_of[t] for t in hist if t in c1_of))
            if not hist_c1:
                continue
            last = {}
            for pos, t in enumerate(hist):
                if t in c1_of:
                    last[c1_of[t]] = pos
            tops = {'index': {c for c, _ in sorted(hist_c1.items(), key=lambda kv: (-kv[1], kv[0]))[:TOPK]}, 'recent': {c for c, _ in sorted(hist_c1.items(), key=lambda kv: (-kv[1], -last[kv[0]]))[:TOPK]}}
            hist_set = {t for s in sessions[:ti] for t in s['track_ids']}
            targets = [t for t in sessions[ti]['track_ids'] if t in index][:K_TARGET]
            for t in targets:
                side = 'repeat' if t in hist_set else 'explore'
                cnt[f'{side}_n'] += 1
                for tb, top in tops.items():
                    cnt[f'{side}_freq_hit_{tb}'] += c1_of[t] in top
            j = prob_of.get(key)
            if j is not None and len(hist_c1) >= 3:
                cs = sorted(hist_c1)
                p = c1_prob[j][cs]
                f = np.array([hist_c1[c] for c in cs], dtype=float)
                rp, rf = (_rank(p), _rank(f))
                sd = (rp - rp.mean(), rf - rf.mean())
                den = np.sqrt((sd[0] ** 2).sum() * (sd[1] ** 2).sum())
                if den > 0:
                    spearman += float((sd[0] * sd[1]).sum() / den)
                    n_rho += 1
    rank0 = npz['rank'][:, 0]
    is_rep = npz['is_repeat']
    out = {'tag': args.tag, 'tiger_explore_c1_top10': float((rank0[~is_rep] <= TOPK).mean()), 'tiger_repeat_c1_top10': float((rank0[is_rep] <= TOPK).mean()), 'explore_targets': cnt['explore_n'], 'explore_c1_top10_by_history_count': cnt['explore_freq_hit_index'] / cnt['explore_n'], 'explore_c1_top10_tiebreak_recent': cnt['explore_freq_hit_recent'] / cnt['explore_n'], 'repeat_targets': cnt['repeat_n'], 'repeat_c1_top10_by_history_count': cnt['repeat_freq_hit_index'] / cnt['repeat_n'], 'repeat_c1_top10_tiebreak_recent': cnt['repeat_freq_hit_recent'] / cnt['repeat_n'], 'mean_spearman_c1prob_vs_history_count': spearman / max(n_rho, 1), 'n_samples_for_spearman': n_rho}
    print(json.dumps(out, indent=2))
    with open(ROOT / f'results/audit/t06/{args.tag}_c1_frequency_baseline.json', 'w') as f:
        json.dump(out, f, indent=2)

def _rank(x):
    order = np.argsort(np.argsort(-x))
    return order.astype(float)
if __name__ == '__main__':
    main()
