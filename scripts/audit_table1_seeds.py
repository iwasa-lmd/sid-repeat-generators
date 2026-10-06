import json, pickle, sys
from pathlib import Path
from statistics import mean, stdev
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_pred_health as ph
KEYS = ['Recall@10', 'NDCG@10', 'Recall^Rep@10', 'NDCG^Rep@10', 'Recall^Exp@10', 'NDCG^Exp@10', 'RepRatio_pred', 'RepBias']
S = (42, 43, 44)
RUNS = {'music4all': {'LETTER': ['out/letter/music4all/seed42', 'out/letter/music4all/seed43', 'out/letter/music4all/seed44'], 'TIGER': ['out/tiger/music4all/seed42', 'out/tiger/music4all/seed43', 'out/tiger/music4all/seed44'], 'DIGER': ['out/diger/music4all/seed42', 'out/diger/music4all/seed43_interim', 'out/diger/music4all/seed44_interim'], 'FusID': ['out/fusid/music4all/seed42', 'out/fusid/music4all/seed43', 'out/fusid/music4all/seed44'], 'SASRec': ['out/sasrec/music4all/seed42', 'out/sasrec/music4all/seed43', 'out/sasrec/music4all/seed44'], 'BERT4Rec': ['out/bert4rec/music4all/seed42', 'out/bert4rec/music4all/seed43', 'out/bert4rec/music4all/seed44'], 'FDSA': ['out/fdsa/music4all/seed42', 'out/fdsa/music4all/seed43', 'out/fdsa/music4all/seed44'], 'HSTU': ['out/hstu/music4all/seed42', 'out/hstu/music4all/seed43', 'out/hstu/music4all/seed44'], 'RPG': ['out/rpg/music4all/seed42', 'out/rpg/music4all/seed43', 'out/rpg/music4all/seed44']}, 'yambda': {'DIGER': ['out/diger/yambda/seed42', 'out/diger/yambda/seed43', 'out/diger/yambda/seed44'], 'LETTER': ['out/letter/yambda/seed42', 'out/letter/yambda/seed43', 'out/letter/yambda/seed44'], 'TIGER': ['out/tiger/yambda/seed42', 'out/tiger/yambda/seed43', 'out/tiger/yambda/seed44'], 'SASRec': ['out/sasrec/yambda/seed42', 'out/sasrec/yambda/seed43', 'out/sasrec/yambda/seed44'], 'BERT4Rec': ['out/bert4rec/yambda/seed42', 'out/bert4rec/yambda/seed43', 'out/bert4rec/yambda/seed44'], 'FDSA': ['out/fdsa/yambda/seed42', 'out/fdsa/yambda/seed43', 'out/fdsa/yambda/seed44'], 'HSTU': ['out/hstu/yambda/seed42', 'out/hstu/yambda/seed43', 'out/hstu/yambda/seed44'], 'RPG': ['out/rpg/yambda/seed42', 'out/rpg/yambda/seed43', 'out/rpg/yambda/seed44']}}
ALIGN_NEEDED = {'yambda': {'SASRec', 'BERT4Rec', 'FDSA', 'HSTU', 'RPG'}}
REF = {'music4all': {'Recency (history only)': [0.1722, 0.1696, 0.239, 0.2185, 0, 0, 1.0, 0.357], 'ACT-R (history only)': [0.1663, 0.1684, 0.2235, 0.2139, 0, 0, 1.0, 0.357]}, 'yambda': {'ACT-R (history only)': [0.1186, 0.122, 0.1588, 0.1492, 0, 0, 1.0, 0.38], 'Recency (history only)': [0.0968, 0.094, 0.1329, 0.1162, 0, 0, 1.0, 0.38]}}

def metrics_for(dataset, model, run, ctx):
    d = ROOT / run
    if model in ALIGN_NEEDED.get(dataset, set()):
        with open(d / 'test_predictions.pkl', 'rb') as f:
            preds = pickle.load(f)
        _, rec, _, _ = ph.audit_one(preds, *ctx)
        return {k: rec[k] for k in KEYS}
    p = d / 'test_metrics_pisa.json'
    m = json.load(open(p))
    return {k: m[k] for k in KEYS}

def main():
    out = {}
    for dataset, models in RUNS.items():
        with open(ph.PROCESSED[dataset] / 'user_sessions.pkl', 'rb') as f:
            us = pickle.load(f)
        us = {u: s for u, s in us.items() if len(s) >= ph.MIN_SESSIONS}
        catalog = {t for ss in us.values() for s in ss for t in s['track_ids']}
        with open(ph.PROCESSED[dataset] / 'index_content.json') as f:
            align = set(json.load(f))
        ev = ph.load_eval_module()
        ctx = (us, catalog, ev, align)
        out[dataset] = {}
        for model, runs in models.items():
            vals = [metrics_for(dataset, model, r, ctx) for r in runs]
            out[dataset][model] = {'runs': runs, 'per_seed': vals, 'mean': {k: mean((v[k] for v in vals)) for k in KEYS}, 'sd': {k: stdev((v[k] for v in vals)) for k in KEYS}}
            mm, sd = (out[dataset][model]['mean'], out[dataset][model]['sd'])
            print(f"{dataset:9s}{model:9s} R {mm['Recall@10']:.4f}±{sd['Recall@10']:.4f}  Exp {mm['Recall^Exp@10']:.5f}±{sd['Recall^Exp@10']:.5f}  pred {mm['RepRatio_pred']:.4f}±{sd['RepRatio_pred']:.4f}  bias {mm['RepBias']:+.3f}±{sd['RepBias']:.3f}", flush=True)
    out['reference_rerankers'] = REF
    (ROOT / 'results/audit/table1_seeds.json').write_text(json.dumps(out, indent=1))
if __name__ == '__main__':
    main()
