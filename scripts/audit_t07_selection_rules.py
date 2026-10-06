import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
KEYS = ['Recall@10', 'Recall^Rep@10', 'Recall^Exp@10', 'RepBias']
SKIP = {'cooc_only', 'cooc_prev_item', 'repeat_only/tiger'}

def pick(rows, rule, r10_floor):
    idx = range(len(rows))
    if rule == 'overall':
        return max(idx, key=lambda i: rows[i]['Recall@10'])
    if rule == 'bias005':
        ok = [i for i in idx if abs(rows[i]['RepBias']) <= 0.05]
        return max(ok, key=lambda i: rows[i]['Recall@10']) if ok else min(idx, key=lambda i: abs(rows[i]['RepBias']))
    ok = [i for i in idx if rows[i]['Recall@10'] >= r10_floor]
    return max(ok, key=lambda i: rows[i]['Recall^Exp@10']) if ok else max(idx, key=lambda i: rows[i]['Recall@10'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    t07 = json.load(open(ROOT / f'results/audit/t07/{args.tag}_fusion_ablation.json'))
    families = {k: v for k, v in zip(t07['grids']['valid'], t07['grids']['valid'].values()) if k not in SKIP}
    grids = {fam: (t07['grids']['valid'][fam], t07['grids']['test'][fam]) for fam in families}
    t08_path = ROOT / f'results/audit/t08/{args.tag}_explore_expert.json'
    if t08_path.exists():
        t08 = json.load(open(t08_path))
        for name, v in t08['fusion'].items():
            grids[f't08_fusion/{name}'] = (v['grids']['valid'], v['grids']['test'])
    r10_floor = 0.9 * t07['grids']['valid']['repeat_only/tiger'][0]['Recall@10']
    out = {'tag': args.tag, 'explore_rule_valid_R@10_floor': r10_floor, 'families': {}}
    for fam, (vrows, trows) in grids.items():
        out['families'][fam] = {}
        for rule in ('overall', 'bias005', 'explore'):
            i = pick(vrows, rule, r10_floor)
            out['families'][fam][rule] = {'config': {k: v for k, v in vrows[i].items() if k not in KEYS and (not k.startswith(('NDCG', 'RepRatio')))}, 'valid': {k: vrows[i][k] for k in KEYS}, 'test': {k: trows[i][k] for k in KEYS}}
    with open(ROOT / f'results/audit/t07/{args.tag}_selection_rules.json', 'w') as f:
        json.dump(out, f, indent=2)
    for fam, rules in out['families'].items():
        for rule, r in rules.items():
            t = r['test']
            print(f"{fam:26s} {rule:8s} {r['config']} test R@10={t['Recall@10']:.4f} Rep={t['Recall^Rep@10']:.4f} Exp={t['Recall^Exp@10']:.4f} Bias={t['RepBias']:+.3f}")
if __name__ == '__main__':
    main()
