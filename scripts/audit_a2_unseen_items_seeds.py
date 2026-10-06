import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
N_TEST, N_VALID, MIN_S = (10, 5, 50)
sessions = pickle.load(open(ROOT / 'processed/user_sessions.pkl', 'rb'))
users = [u for u, s in sessions.items() if len(s) >= MIN_S]
seen_any, seen_target = (set(), set())
for u in users:
    ss = sessions[u]
    te = len(ss) - N_TEST - N_VALID
    for i, s in enumerate(ss[:te]):
        seen_any.update(s['track_ids'])
        if i >= 1 and (i - 1) % 5 == 0:
            seen_target.update(s['track_ids'][:10])

def exploration_recall(pred_path):
    preds = pickle.load(open(pred_path, 'rb'))
    out = {k: [] for k in ('all', 'seen_any', 'seen_target')}
    n_expl = {k: 0 for k in out}
    n_tot = 0
    for key, p in preds.items():
        u, k = str(key).split('@')
        u = int(u)
        k = int(k)
        ss = sessions[u]
        t = len(ss) - N_TEST + k
        hist = {x for s in ss[:t] for x in s['track_ids']}
        tg = [x for x in p['target_track_ids'] if x not in hist]
        rec = set(p['rec_track_ids'][:10])
        n_tot += len(tg)
        for name, sel in (('all', tg), ('seen_any', [x for x in tg if x in seen_any]), ('seen_target', [x for x in tg if x in seen_target])):
            if sel:
                out[name].append(sum((x in rec for x in sel)) / len(sel))
                n_expl[name] += len(sel)
    return ({k: float(np.mean(v)) for k, v in out.items()}, n_expl, n_tot)
import numpy as np
runs = {'TIGER': ['out/tiger/music4all/seed42', 'out/tiger/music4all/seed43', 'out/tiger/music4all/seed44'], 'SASRec': ['out/sasrec/music4all/seed42', 'out/sasrec/music4all/seed43', 'out/sasrec/music4all/seed44']}
res = {}
for name, dirs in runs.items():
    allv, seenv = ([], [])
    for d in dirs:
        r, n, tot = exploration_recall(ROOT / d / 'test_predictions.pkl')
        allv.append(r['all'])
        seenv.append(r['seen_any'])
        print(name, d.split('/')[-1], 'all %.5f seen_any %.5f' % (r['all'], r['seen_any']), flush=True)
    res[name] = {'all': allv, 'seen_any': seenv, 'all_mean': float(np.mean(allv)), 'seen_any_mean': float(np.mean(seenv))}
    print(name, 'MEAN all %.5f  seen_any %.5f' % (res[name]['all_mean'], res[name]['seen_any_mean']))
(ROOT / 'results/audit/a2_unseen_items_seeds.json').write_text(json.dumps(res, indent=1))
