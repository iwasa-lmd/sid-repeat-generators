import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_t08_explore_expert import build_split, fit_calibration, fused_lists
from audit_t07_fusion_ablation import ROOT, TOP_K, quota, ranked
from audit_pred_health import load_eval_module
COLS = {'Recall@10': ('recall', None), 'Recall^Rep@10': ('recall_rep', 'has_repeat_target'), 'Recall^Exp@10': ('recall_exp', 'has_explore_target'), 'RepBias': ('rep_bias', None)}

def per_sample(ev, recs, lists):
    keys, rows = ([], [])
    for r in recs:
        if r['key'] not in lists:
            continue
        m = ev.evaluate_user(lists[r['key']], r['targets'], r['flags'], k=TOP_K, user_history_set=r['hset'])
        keys.append(r['key'])
        rows.append([float(m[c]) for c in ('recall', 'recall_rep', 'recall_exp', 'rep_bias', 'has_repeat_target', 'has_explore_target')])
    arr = np.array(rows)
    names = ['recall', 'recall_rep', 'recall_exp', 'rep_bias', 'has_repeat_target', 'has_explore_target']
    return {'keys': np.array(keys), **{n: arr[:, i] for i, n in enumerate(names)}}

def paired_ci(a, b, n_boot, rng):
    common = sorted(set(a['keys'].tolist()) & set(b['keys'].tolist()))
    ia = {k: i for i, k in enumerate(a['keys'])}
    ib = {k: i for i, k in enumerate(b['keys'])}
    pa, pb = (np.array([ia[k] for k in common]), np.array([ib[k] for k in common]))
    users = np.array([k.split('@')[0] for k in common])
    uniq, inv = np.unique(users, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
    out = {'n_samples': len(common), 'n_users': len(uniq)}
    for name, (col, mask) in COLS.items():
        w = a[mask][pa] if mask else np.ones(len(common))
        stats = []
        for d in (a, b):
            p = pa if d is a else pb
            num = np.bincount(inv, weights=d[col][p] * w, minlength=len(uniq))
            den = np.bincount(inv, weights=w, minlength=len(uniq))
            stats.append((num.sum() / den.sum(), counts @ num / (counts @ den)))
        diff = stats[0][1] - stats[1][1]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[name] = {'a': float(stats[0][0]), 'b': float(stats[1][0]), 'diff': float(stats[0][0] - stats[1][0]), 'ci95': [float(lo), float(hi)]}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--alt_window', type=int, required=True)
    ap.add_argument('--tiger_scores_dir', required=True)
    ap.add_argument('--n_cand', type=int, default=50)
    ap.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args()
    t07 = json.load(open(ROOT / f'results/audit/t07/{args.tag}_fusion_ablation.json'))['summary']
    t08 = json.load(open(ROOT / f'results/audit/t08/{args.tag}_explore_expert.json'))
    cfg_f1 = t07['gated_calib/tiger']['config_selected_on_valid']
    cfg_f3 = t07['fixed_calib/tiger']['config_selected_on_valid']
    cfg_f5 = t07['quota/tiger']['config_selected_on_valid']
    hybrid = t08['best_explore_expert_on_valid']
    cfg_h = t08['fusion'][hybrid]['config_selected_on_valid']
    valid = build_split(args, 'valid')
    t0 = time.perf_counter()
    fit_calibration(valid, ['cooc'])
    fit_seconds = time.perf_counter() - t0
    calib = fit_calibration(valid, ['cooc', hybrid])
    n_valid = len(valid)
    del valid
    test = build_split(args, 'test')
    ev = load_eval_module()
    systems = {'F1': per_sample(ev, test, fused_lists(test, 'cooc', calib, cfg_f1['M0'], cfg_f1['beta'])), 'F3': per_sample(ev, test, fused_lists(test, 'cooc', calib, cfg_f3['M0'], 0.0)), 'F5_tiger_quota': per_sample(ev, test, {r['key']: quota(ranked(*r['rep']), r['experts']['cooc'][0], cfg_f5['k_rep']) for r in test}), f'hybrid({hybrid})': per_sample(ev, test, fused_lists(test, hybrid, calib, cfg_h['M0'], cfg_h['beta']))}
    del test
    ps_tag = args.tag if args.tag == 'music4all' else f'{args.tag}-aligned'
    for model in ('TIGER', 'SASRec', 'FDSA'):
        d = np.load(ROOT / f'results/audit/per_sample/{ps_tag}_{model}.npz')
        systems[f'table2/{model}'] = {k: d[k] for k in d.files}
    rng = np.random.default_rng(0)
    hname = f'hybrid({hybrid})'
    pairs = [('F1', 'F3'), ('F1', 'F5_tiger_quota'), (hname, 'F1')]
    pairs += [(s, f'table2/{m}') for s in ('F1', hname) for m in ('TIGER', 'SASRec', 'FDSA')]
    result = {'tag': args.tag, 'configs': {'F1': cfg_f1, 'F3': cfg_f3, 'F5_tiger_quota': cfg_f5, hname: cfg_h}, 'calibration_and_gate_fit_seconds': fit_seconds, 'n_valid_samples': n_valid, 'comparisons': {f'{a} − {b}': paired_ci(systems[a], systems[b], args.n_boot, rng) for a, b in pairs}}
    with open(ROOT / f'results/audit/t07/{args.tag}_bootstrap_main.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(f'calibration+gate fit: {fit_seconds:.1f}s on {n_valid} valid samples')
    for name, c in result['comparisons'].items():
        print(name, ' | '.join((f"{k} {v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]" for k, v in c.items() if isinstance(v, dict))))
if __name__ == '__main__':
    main()
