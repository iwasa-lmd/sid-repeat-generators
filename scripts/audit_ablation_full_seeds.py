import json
from pathlib import Path
from statistics import mean, stdev
ROOT = Path(__file__).resolve().parents[1]
FILES = lambda tag: [f'{tag}_fusion_ablation.json', f'{tag}_fusion_ablation_seed43_ts.json', f'{tag}_fusion_ablation_seed44_ts.json']
KEYS = ['Recall@10', 'Recall^Rep@10', 'Recall^Exp@10', 'RepBias']
CONDS = [('F1', 'gated_calib/tiger'), ('F2', 'gated_calib/actr_proxy'), ("F2'", 'gated_calib/recency'), ('F3', 'uncalib_rrf/tiger'), ('F4', 'fixed_calib/tiger'), ("F5'", 'quota/recency'), ('F5', 'quota/tiger'), ('F6', 'quota/sasrec'), ('cooc', 'cooc_only'), ('cooc_prev', 'cooc_prev_item'), ('tiger_only', 'repeat_only/tiger')]
out = {}
for tag in ('music4all', 'yambda'):
    runs = [json.load(open(ROOT / 'results/audit/t07' / f))['summary'] for f in FILES(tag)]
    out[tag] = {}
    for name, key in CONDS:
        vals = [r[key]['test_at_valid_selection'] if 'test_at_valid_selection' in r[key] else r[key] for r in runs]
        out[tag][name] = {k: {'mean': mean((v.get(k, float('nan')) for v in vals)), 'sd': stdev((v.get(k, float('nan')) for v in vals))} for k in KEYS}
        out[tag][name]['config'] = [r[key].get('config_selected_on_valid') for r in runs]
(ROOT / 'results/audit/ablation_full_seeds.json').write_text(json.dumps(out, indent=1))
for tag in out:
    for name, _ in CONDS:
        m = out[tag][name]
        print(tag, name, ' '.join((f"{m[k]['mean']:.4f}±{m[k]['sd']:.4f}" for k in KEYS)), m['config'])
