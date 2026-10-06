import argparse, heapq, json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from diag_bigram_explore import ROOT, _ds, score_items
from timesafe_cooc import time_safe_stream
from audit_t07_fusion_ablation import evaluate, TOP_K
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--processed_dir', default='processed')
ap.add_argument('--W', type=int, required=True)
a = ap.parse_args()
ds = _ds(a.processed_dir, 'valid')
with open(ROOT / a.processed_dir / 'user_sessions.pkl', 'rb') as f:
    sessions = pickle.load(f)
GRID = [(k, g) for k in (1, 3, 5, 10) for g in (1.0, 0.5)]
recs = {c: [] for c in GRID}
lists = {c: {} for c in GRID}
for si, s, tbls, pop, pop_common in time_safe_stream(ds.samples, sessions, 'valid', [a.W]):
    hist = s.get('history_track_ids', [])
    hset = s['user_history_set']
    if not hist:
        continue
    key = str(s['user_id'])
    for k, g in GRID:
        sc = score_items(hist, tbls[a.W], k, g)
        top = heapq.nlargest(TOP_K, ((v, pop.get(t, 0), t) for t, v in sc.items() if t not in hset))
        items = [t for _, _, t in top]
        for t in pop_common:
            if len(items) >= TOP_K:
                break
            if t not in hset and t not in sc:
                items.append(t)
        lists[k, g][key] = items
    recs[GRID[0]].append({'key': key, 'targets': s['target_track_ids'], 'flags': s['is_repeat_flags'], 'hset': hset})
out = {}
for c in GRID:
    m = evaluate(recs[GRID[0]], lists[c])
    out[f'k{c[0]}_g{c[1]}'] = m['Recall^Exp@10']
    print(a.tag, 'W', a.W, c, round(m['Recall^Exp@10'], 5), flush=True)
(ROOT / f'results/audit/t07/hparam_ts_{a.tag}_W{a.W}.json').write_text(json.dumps(out, indent=1))
