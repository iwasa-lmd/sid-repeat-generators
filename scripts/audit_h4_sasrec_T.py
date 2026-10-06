import argparse, json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.data.music4all_session import Music4AllSASRecDataset, music4all_sasrec_eval_collate, build_item_mapping
from genrec.models.sasrec import SASRec
from audit_h4_mass_compare import stats, summarize
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--name', required=True)
a = ap.parse_args()
dev = torch.device('cuda')
sessions = pickle.load(open(ROOT / 'processed/user_sessions.pkl', 'rb'))
imap = build_item_mapping(sessions, min_sessions=50)
del sessions
model = SASRec(num_items=len(imap), max_seq_len=200, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(dev)
model.load_state_dict(torch.load(ROOT / a.ckpt, map_location=dev))
model.eval()
kw = dict(root='processed', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)

def logits_for(split, n):
    tds = Music4AllTIGERDataset(sid_type='content', train_test_split=split, **kw)
    picks = tds.samples[::max(1, len(tds.samples) // n)][:n]
    sds = Music4AllSASRecDataset(train_test_split=split, item_mapping=imap, **kw)
    by_id = {str(s['user_id']): s for s in sds.samples}
    out = []
    with torch.no_grad():
        for s in picks:
            ss = by_id[str(s['user_id'])]
            lg = model.predict_last_logits(music4all_sasrec_eval_collate([ss], 200)['input_ids'].to(dev)).float()[0]
            out.append((s, lg))
    return out
valid = logits_for('valid', 300)
grid = np.exp(np.linspace(np.log(0.4), np.log(3), 61))
nlls = []
for T in grid:
    tot = []
    for s, lg in valid:
        l = lg.clone()
        l[0] = float('-inf')
        lp = torch.log_softmax(l / T, 0)
        tg = [imap[t] for t in s['target_track_ids'] if t in imap]
        if tg:
            tot.append(-float(lp[tg].mean()))
    nlls.append(float(np.mean(tot)))
Ts = float(grid[int(np.argmin(nlls))])
test = logits_for('test', 1000)
res = {'T_star_valid': Ts, 'nll_at_T1': nlls[int(np.argmin(abs(grid - 1)))], 'nll_at_Tstar': min(nlls)}
for name, T in (('T1', 1.0), ('Tstar', Ts)):
    rows = []
    for s, lg in test:
        hist = torch.zeros_like(lg, dtype=torch.bool)
        hist[torch.tensor([imap[t] for t in s['user_history_set'] if t in imap], device=dev)] = True
        uni = torch.ones_like(hist)
        uni[0] = False
        rows.append(stats(lg / T, hist, uni))
    res[name] = {k: v for k, v in summarize(rows).items()}
(ROOT / f'results/audit/h4_sasrec_T_{a.name}.json').write_text(json.dumps(res, indent=1))
print(a.name, 'T*=%.3f' % Ts, {n: {k: round(v['value'], 4) for k, v in res[n].items() if k in ('mass_hist', 'ratio', 'top1_expl', 'top10_rep')} for n in ('T1', 'Tstar')})
