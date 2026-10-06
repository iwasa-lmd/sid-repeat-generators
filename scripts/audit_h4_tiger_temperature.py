import json, os, sys
NS = int(os.environ.get('NS', '1000'))
TAG = os.environ.get('TAG', '')
VTAG = os.environ.get('VTAG', '')
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from genrec.data.music4all_tiger import Music4AllTIGERDataset

def load(split):
    n = 300 if split == 'valid' else NS
    ds = Music4AllTIGERDataset(root='processed', sid_type='content', train_test_split=split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    picks = ds.samples[::max(1, len(ds.samples) // n)][:n]
    z = np.load(ROOT / f"results/audit/h4_lp_tiger{(VTAG + '_valid' if split == 'valid' else TAG)}.npz", allow_pickle=True)
    assert [str(x) for x in z['ids']] == [str(s['user_id']) for s in picks]
    return (ds, picks, torch.tensor(z['lp'], dtype=torch.float64))
ds, vp, vlp = load('valid')
sid_of = {t: tuple((int(x) for x in s)) for t, s in ds.sid_index.items()}
uniq = sorted(set(sid_of.values()))
uidx = {s: i for i, s in enumerate(uniq)}
vtg = [[uidx[sid_of[t]] for t in s['target_track_ids']] for s in vp]

def nll(T):
    P = torch.log_softmax(vlp / T, dim=1)
    return float(np.mean([-float(P[i, vtg[i]].mean()) for i in range(len(vp))]))
grid = np.exp(np.linspace(np.log(0.4), np.log(3), 61))
vals = [nll(T) for T in grid]
Ts = float(grid[int(np.argmin(vals))])
_, tp, tlp = load('test')
hist = [torch.tensor(sorted({uidx[sid_of[t]] for t in s['user_history_set'] if t in sid_of})) for s in tp]

def stats(T):
    m, r, e, h = ([], [], [], [])
    for i in range(len(tp)):
        p = torch.softmax(tlp[i] / T, dim=0)
        hm = torch.zeros(len(p), dtype=torch.bool)
        hm[hist[i]] = True
        m.append(float(p[hm].sum()))
        th, te = (float(p[hm].max()), float(p[~hm].max()))
        r.append(th / te)
        e.append(te)
        h.append(th)
    return dict(mass_hist=float(np.mean(m)), ratio_median=float(np.median(r)), top1_expl=float(np.mean(e)), top1_hist=float(np.mean(h)))
res = {'T_star_valid': Ts, 'nll_valid_at_Tstar': min(vals), 'nll_valid_at_T1': nll(1.0), 'test_T1': stats(1.0), 'test_Tstar': stats(Ts), 'n_valid': len(vp), 'n_test': len(tp)}
Path(ROOT / f'results/audit/h4_tiger_temperature{TAG}.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
