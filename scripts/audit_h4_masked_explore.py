import json, os, pickle, sys
NS = int(os.environ.get('NS', '1000'))
TAG = os.environ.get('TAG', '')
SASCK = os.environ.get('SASCK', 'out/sasrec_ce/music4all/best_model.pt')
OUTTAG = os.environ.get('OUTTAG', TAG)
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.data.music4all_session import Music4AllSASRecDataset, music4all_sasrec_eval_collate, build_item_mapping
from genrec.models.sasrec import SASRec

def boot(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return (float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
ds = Music4AllTIGERDataset(root='processed', sid_type='content', train_test_split='test', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
picks = ds.samples[::max(1, len(ds.samples) // NS)][:NS]
z = np.load(ROOT / f'results/audit/h4_lp_tiger{TAG}.npz', allow_pickle=True)
LP, ids = (z['lp'], [str(x) for x in z['ids']])
assert ids == [str(s['user_id']) for s in picks]
sid_of = {t: tuple((int(x) for x in s)) for t, s in ds.sid_index.items()}
uniq = sorted(set(sid_of.values()))
uidx = {s: i for i, s in enumerate(uniq)}
rep_track = {}
for t in ds.track_id_list:
    if t in sid_of and uidx[sid_of[t]] not in rep_track:
        rep_track[uidx[sid_of[t]]] = t
with open(ROOT / 'processed/user_sessions.pkl', 'rb') as f:
    sessions = pickle.load(f)
imap = build_item_mapping(sessions, min_sessions=50)
del sessions
catalog = np.zeros(len(uniq), bool)
for t, s in sid_of.items():
    if t in imap:
        catalog[uidx[s]] = True

def recall_exp(rec_tracks, targets, hist):
    tg = [t for t in targets if t not in hist]
    return None if not tg else sum((t in set(rec_tracks) for t in tg)) / len(tg)
PER = {}
res = {}
for name, restrict in (('TIGER (exact, history masked)', False), ('TIGER (exact, history masked, SASRec catalog)', True), ('TIGER (exact, unmasked)', None)):
    vals = []
    pv = []
    for lp, s in zip(LP, picks):
        hist = s['user_history_set']
        sc = lp.astype(np.float64).copy()
        if restrict is not None:
            for t in hist:
                if t in sid_of:
                    sc[uidx[sid_of[t]]] = -np.inf
            if restrict:
                sc[~catalog] = -np.inf
        top = np.argpartition(-sc, 10)[:10]
        top = top[np.argsort(-sc[top])]
        v = recall_exp([rep_track[i] for i in top], s['target_track_ids'], hist)
        pv.append(np.nan if v is None else v)
        if v is not None:
            vals.append(v)
    PER[name] = np.array(pv)
    res[name] = dict(zip(('value', 'lo', 'hi'), boot(vals)), n=len(vals))
dev = torch.device('cuda')
model = SASRec(num_items=len(imap), max_seq_len=200, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(dev)
model.load_state_dict(torch.load(ROOT / SASCK, map_location=dev))
model.eval()
sds = Music4AllSASRecDataset(root='processed', train_test_split='test', l_history=20, k_target=10, min_sessions=50, item_mapping=imap, n_test_sessions=10, n_valid_sessions=5, train_step=5)
by_id = {str(s['user_id']): s for s in sds.samples}
id2t = {v: k for k, v in imap.items()}
for masked in (True, False):
    vals = []
    pv = []
    with torch.no_grad():
        for s in picks:
            ss = by_id[str(s['user_id'])]
            lg = model.predict_last_logits(music4all_sasrec_eval_collate([ss], 200)['input_ids'].to(dev)).float()[0]
            lg[0] = -1000000000.0
            hist = s['user_history_set']
            if masked:
                hi = torch.tensor([imap[t] for t in hist if t in imap], device=dev)
                lg[hi] = -1000000000.0
            top = torch.topk(lg, 10).indices.tolist()
            v = recall_exp([id2t[i] for i in top], ss['target_track_ids'], hist)
            pv.append(np.nan if v is None else v)
            if v is not None:
                vals.append(v)
    PER['SASRec (history masked)' if masked else 'SASRec (unmasked)'] = np.array(pv)
    res['SASRec (history masked)' if masked else 'SASRec (unmasked)'] = dict(zip(('value', 'lo', 'hi'), boot(vals)), n=len(vals))
import heapq
from collections import Counter
sys.path.insert(0, str(ROOT / 'external/genrec/scripts'))
from diag_bigram_explore import build_cooccur_table, score_items
with open(ROOT / 'processed/user_sessions.pkl', 'rb') as f:
    allses = pickle.load(f)
from timesafe_cooc import time_safe_stream
pv_by = {}
for si, s, tbls, pop, pop_common in time_safe_stream(picks, allses, 'test', [3]):
    table = tbls[3]
    hist = s.get('history_track_ids', [])
    hset = s['user_history_set']
    sc = score_items(hist, table, 10, 1.0)
    top = heapq.nlargest(10, ((v, pop.get(t, 0), t) for t, v in sc.items() if t not in hset))
    items = [t for _, _, t in top]
    for t in pop_common:
        if len(items) >= 10:
            break
        if t not in hset and t not in sc:
            items.append(t)
    pv_by[si] = recall_exp(items, s['target_track_ids'], hset)
del allses
pv = [np.nan if pv_by[i] is None else pv_by[i] for i in range(len(picks))]
vals = [v for v in pv_by.values() if v is not None]
PER['Co-occurrence (history excluded)'] = np.array(pv)
res['Co-occurrence (history excluded)'] = dict(zip(('value', 'lo', 'hi'), boot(vals)), n=len(vals))
ok = ~(np.isnan(PER['SASRec (history masked)']) | np.isnan(PER['TIGER (exact, history masked)']) | np.isnan(PER['Co-occurrence (history excluded)']))
rng = np.random.default_rng(0)

def pair(a, b):
    d = (PER[a] - PER[b])[ok]
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
res['paired'] = {'SASRec_masked - TIGER_masked': pair('SASRec (history masked)', 'TIGER (exact, history masked)'), 'Cooc - TIGER_masked': pair('Co-occurrence (history excluded)', 'TIGER (exact, history masked)'), 'Cooc - SASRec_masked': pair('Co-occurrence (history excluded)', 'SASRec (history masked)')}
Path(ROOT / f'results/audit/h4_masked_explore{OUTTAG}.json').write_text(json.dumps(res, indent=1))
for k, v in res.items():
    if k == 'paired':
        for kk, vv in v.items():
            print(f"  paired {kk:32s} diff = {vv['diff']:+.4f} [{vv['lo']:+.4f}, {vv['hi']:+.4f}]")
    else:
        print(f"{k:48s} Recall^Exp@10 = {v['value']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]  (n={v['n']})")
