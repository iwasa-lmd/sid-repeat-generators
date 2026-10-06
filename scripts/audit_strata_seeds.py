import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_pred_health as ph
from audit_stratified import sample_features, quantile_bins
from audit_table1_seeds import RUNS, ALIGN_NEEDED
MODELS = {'music4all': ['TIGER', 'LETTER', 'DIGER', 'FusID', 'SASRec', 'BERT4Rec', 'RPG'], 'yambda': ['TIGER', 'LETTER', 'DIGER', 'SASRec', 'BERT4Rec', 'RPG']}
out = {}
for ds, models in MODELS.items():
    us = pickle.load(open(ph.PROCESSED[ds] / 'user_sessions.pkl', 'rb'))
    us = {u: s for u, s in us.items() if len(s) >= ph.MIN_SESSIONS}
    catalog = {t for ss in us.values() for s in ss for t in s['track_ids']}
    sid_items = set(json.load(open(ph.PROCESSED[ds] / 'index_content.json')))
    ev = ph.load_eval_module()
    feats, _ = sample_features(us, sid_items)
    per = {}
    for m in models:
        for si in range(3):
            preds = pickle.load(open(ROOT / RUNS[ds][m][si] / 'test_predictions.pkl', 'rb'))
            align = sid_items if m in ALIGN_NEEDED.get(ds, set()) else None
            _, _, keys, col = ph.audit_one(preds, us, catalog, ev, align)
            per[m, si] = {k: (col['rep_ratio_pred'][i], col['rep_ratio_truth'][i]) for i, k in enumerate(keys)}
            del preds
            print(ds, m, si, len(keys), flush=True)
    order = sorted(set.intersection(*(set(v) for v in per.values())))
    X = np.array([feats[k][0] for k in order])
    edges, b = quantile_bins(X)
    res = []
    for j in range(len(edges) - 1):
        sel = np.where(b == j)[0]
        row = {'range': [float(edges[j]), float(edges[j + 1])], 'n_samples': int(len(sel))}
        truth = float(np.mean([per[models[0], 0][order[i]][1] for i in sel]))
        row['truth'] = truth
        for m in models:
            vals = [float(np.mean([per[m, si][order[i]][0] for i in sel])) for si in range(3)]
            row[m] = {'mean': float(np.mean(vals)), 'sd': float(np.std(vals, ddof=1)), 'per_seed': vals}
        res.append(row)
    out[ds] = res
(ROOT / 'results/audit/strata_seeds.json').write_text(json.dumps(out, indent=1))
for ds in out:
    print(ds, [(round(r['truth'], 3), {m: round(r[m]['mean'], 3) for m in ('TIGER', 'SASRec')}) for r in out[ds]])
