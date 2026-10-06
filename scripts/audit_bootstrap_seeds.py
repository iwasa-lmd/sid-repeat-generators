import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_pred_health as ph
from audit_table1_seeds import RUNS, ALIGN_NEEDED
BASE = ['SASRec', 'BERT4Rec', 'FDSA', 'HSTU']
N_BOOT = 2000

def per_sample(dataset, model, seed_idx, ctx, align_index):
    run = ROOT / RUNS[dataset][model][seed_idx]
    if model == 'DIGER' and dataset == 'music4all' and (seed_idx > 0):
        pass
    with open(run / 'test_predictions.pkl', 'rb') as f:
        preds = pickle.load(f)
    us, catalog, ev, _ = ctx
    use_align = align_index if model in ALIGN_NEEDED.get(dataset, set()) else None
    _, rec, keys, col = ph.audit_one(preds, us, catalog, ev, use_align)
    return (np.array(keys), col)

def main():
    out = {}
    for dataset in ('music4all', 'yambda'):
        with open(ph.PROCESSED[dataset] / 'user_sessions.pkl', 'rb') as f:
            us = pickle.load(f)
        us = {u: s for u, s in us.items() if len(s) >= ph.MIN_SESSIONS}
        catalog = {t for ss in us.values() for s in ss for t in s['track_ids']}
        with open(ph.PROCESSED[dataset] / 'index_content.json') as f:
            align = set(json.load(f))
        ctx = (us, catalog, ph.load_eval_module(), align)
        out[dataset] = {}
        for si, seed in enumerate((42, 43, 44)):
            tk, tc = per_sample(dataset, 'TIGER', si, ctx, align)
            res = {}
            for b in BASE:
                bk, bc = per_sample(dataset, b, si, ctx, align)
                common = sorted(set(tk.tolist()) & set(bk.tolist()))
                ti = {k: i for i, k in enumerate(tk)}
                bi = {k: i for i, k in enumerate(bk)}
                pt = np.array([ti[k] for k in common])
                pb = np.array([bi[k] for k in common])
                users = np.array([k.split('@')[0] for k in common])
                uu, inv = np.unique(users, return_inverse=True)
                n = len(uu)
                rng = np.random.default_rng(0)
                counts = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT)
                res[b] = {'n_samples': len(common), 'n_users': int(n)}
                for name, col in (('Recall@10', 'recall'), ('RepBias', 'rep_bias')):
                    d = tc[col][pt] - bc[col][pb]
                    num = np.bincount(inv, weights=d, minlength=n)
                    den = np.bincount(inv, minlength=n).astype(float)
                    point = d.mean()
                    boots = counts @ num / (counts @ den)
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    res[b][name] = {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'excludes_0': bool(lo > 0 or hi < 0)}
                print(dataset, seed, b, {k: (round(v['diff'], 4), round(v['lo'], 4), round(v['hi'], 4), v['excludes_0']) for k, v in res[b].items() if isinstance(v, dict)}, flush=True)
            out[dataset][str(seed)] = res
    (ROOT / 'results/audit/bootstrap_seeds.json').write_text(json.dumps(out, indent=1))
    ok = all((v[m]['excludes_0'] for ds in out.values() for sd in ds.values() for v in sd.values() for m in ('Recall@10', 'RepBias')))
    print('ALL CIs exclude 0 (every seed, dataset, baseline, both metrics):', ok)
if __name__ == '__main__':
    main()
