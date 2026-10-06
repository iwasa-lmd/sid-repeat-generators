import argparse, json, logging, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np, torch, torch.nn.functional as F
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.data.music4all_session import Music4AllSASRecDataset, music4all_sasrec_eval_collate, build_item_mapping
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
log = logging.getLogger(__name__)
CB, D = (256, 4)

def stats(lp, hist, universe):
    lp = lp[universe]
    h = hist[universe]
    p = torch.softmax(lp.double(), 0)
    top = torch.topk(p, 10).indices
    th = float(p[h].max()) if h.any() else 0.0
    te = float(p[~h].max())
    return dict(mass_hist=float(p[h].sum()), top10_rep=float(h[top].float().mean()), top1_hist=th, top1_expl=te, ratio=th / te if te > 0 else float('nan'), hist_frac=float(h.float().mean()))

def summarize(rows, seed=0, n_boot=2000):
    rng = np.random.default_rng(seed)
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], dtype=float)
        fn = np.nanmedian if k == 'ratio' else np.mean
        bs = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
        out[k] = dict(value=float(fn(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['tiger', 'e2', 'sasrec'])
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--n_samples', type=int, default=1000)
    ap.add_argument('--chunk', type=int, default=2500)
    ap.add_argument('--tag', default='')
    ap.add_argument('--split', default='test', choices=['test', 'valid'])
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--catalog_only', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cuda')
    ds = Music4AllTIGERDataset(root='processed', sid_type='content', train_test_split=a.split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    step = max(1, len(ds.samples) // a.n_samples)
    picks = ds.samples[::step][:a.n_samples]
    with open(ROOT / 'processed/user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    imap = build_item_mapping(sessions, min_sessions=50)
    del sessions
    catalog = set(imap)
    res = {}
    if a.model == 'sasrec':
        from genrec.models.sasrec import SASRec
        ck = a.checkpoint or 'out/sasrec_ce/music4all/best_model.pt'
        model = SASRec(num_items=len(imap), max_seq_len=200, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(dev)
        model.load_state_dict(torch.load(ROOT / ck, map_location=dev))
        model.eval()
        sds = Music4AllSASRecDataset(root='processed', train_test_split='test', l_history=20, k_target=10, min_sessions=50, item_mapping=imap, n_test_sessions=10, n_valid_sessions=5, train_step=5)
        by_id = {str(s['user_id']): s for s in sds.samples}
        rows = []
        with torch.no_grad():
            for s in tqdm(picks, mininterval=30):
                ss = by_id[str(s['user_id'])]
                b = music4all_sasrec_eval_collate([ss], 200)
                lg = model.predict_last_logits(b['input_ids'].to(dev)).float()[0]
                lg[0] = float('-inf')
                hist = torch.zeros_like(lg, dtype=torch.bool)
                hist[torch.tensor([imap[t] for t in s['user_history_set'] if t in imap], device=dev)] = True
                uni = torch.ones_like(hist)
                uni[0] = False
                rows.append(stats(lg / a.temperature, hist, uni))
        res['own'] = summarize(rows)
        res['restricted'] = res['own']
        res['checkpoint'] = ck
    else:
        sid_of = {t: tuple((int(x) for x in s)) for t, s in ds.sid_index.items()}
        uniq = sorted(set(sid_of.values()))
        uidx = {s: i for i, s in enumerate(uniq)}
        U = torch.tensor(uniq, dtype=torch.long, device=dev)
        N = U.size(0)
        cat_flag = np.zeros(N, dtype=bool)
        for t, s in sid_of.items():
            if t in catalog:
                cat_flag[uidx[s]] = True
        restr = torch.from_numpy(cat_flag).to(dev)
        allu = torch.ones(N, dtype=torch.bool, device=dev)
        log.info(f'unique SIDs {N}, in SASRec catalog {int(cat_flag.sum())}')
        rows_own, rows_res, lps = ([], [], [])
        calib = np.zeros((D, 3))
        if a.model == 'tiger':
            from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, load_model
            ck = a.checkpoint or 'out/tiger/music4all/seed42/best_model.pt'
            model = load_model(str(ROOT / ck), dev)
            model.eval()
            cat_idx = torch.nonzero(restr).squeeze(1) if a.catalog_only else torch.arange(N, device=dev)
            Ue = U[cat_idx]
            Ne = Ue.size(0)
            labels = Ue + torch.arange(D, device=dev).view(1, -1) * CB + 1
            dec_in = model.model._shift_right(labels)
            offs = torch.arange(D, device=dev) * CB + 1
            sl = offs.view(1, D, 1) + torch.arange(CB, device=dev).view(1, 1, CB)
            mht = MAX_HISTORY_TOKENS
        else:
            from genrec.models.tiger_nar import TigerNAR
            ck = a.checkpoint or 'out/tiger_nar/music4all/e2_fullscore/best_model.pt'
            model = TigerNAR({'d_model': 128, 'codebook_size': CB, 'sem_id_dim': D, 'num_layers': 4, 'num_decoder_layers': 4, 'd_ff': 1024, 'num_heads': 6, 'dropout_rate': 0.1, 'vocab_size': CB * D + 1})
            st = torch.load(ROOT / ck, map_location='cpu', weights_only=False)
            st = st.get('model_state_dict', st.get('state_dict', st))
            model.load_state_dict(st, strict=False)
            model.to(dev).eval()
            mht = 20 * 10 * D
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for s in tqdm(picks, mininterval=30):
                b = tiger_eval_collate([s], CB, D, mht)
                ids = b['input_ids'].to(dev)
                am = b['attention_mask'].to(dev)
                if a.model == 'tiger':
                    enc = model.model.encoder(input_ids=ids, attention_mask=am)[0]
                    lp_e = torch.empty(Ne, device=dev)
                    for c0 in range(0, Ne, a.chunk):
                        c1 = min(Ne, c0 + a.chunk)
                        n = c1 - c0
                        out = model.model(encoder_outputs=(enc.expand(n, -1, -1),), attention_mask=am.expand(n, -1), decoder_input_ids=dec_in[c0:c1])
                        l = F.log_softmax(out.logits.float().gather(-1, sl.expand(n, -1, -1)), dim=-1)
                        lp_e[c0:c1] = l.gather(-1, Ue[c0:c1].unsqueeze(-1)).squeeze(-1).sum(-1)
                    lp = torch.full((N,), float('-inf'), device=dev)
                    lp[cat_idx] = lp_e
                else:
                    hl = model._head_logits(ids, am)
                    lps_h = [F.log_softmax(h.float(), dim=-1)[0] for h in hl]
                    lp = sum((lps_h[d][U[:, d]] for d in range(D)))
                    P = torch.stack(lps_h).exp().float().cpu().numpy()
                    H = np.array([sid_of[t] for t in s['user_history_set'] if t in sid_of])
                    for sid in s['target_sids']:
                        sel = np.ones(len(H), bool)
                        for l_ in range(D):
                            if not sel.any():
                                break
                            nxt = np.unique(H[sel, l_])
                            calib[l_] += (float(P[l_, nxt].sum()), float(np.any(nxt == sid[l_])), 1.0)
                            sel &= H[:, l_] == sid[l_]
                hist = torch.zeros(N, dtype=torch.bool, device=dev)
                hist[torch.tensor([uidx[sid_of[t]] for t in s['user_history_set'] if t in sid_of], device=dev)] = True
                rows_own.append(stats(lp, hist, allu))
                rows_res.append(stats(lp, hist, restr))
                lps.append(lp.float().cpu().numpy())
                if a.model == 'tiger' and len(lps) % 100 == 0:
                    np.savez_compressed(ROOT / f'results/audit/h4_lp_tiger{a.tag}_partial.npz', lp=np.stack(lps), ids=np.array([str(x['user_id']) for x in picks[:len(lps)]]))
        res['own'], res['restricted'] = (summarize(rows_own), summarize(rows_res))
        res['checkpoint'] = ck
        if a.model == 'e2':
            res['calibration'] = {f'c{l + 1}': {'model_mass_on_history': calib[l, 0] / max(calib[l, 2], 1), 'target_on_history': calib[l, 1] / max(calib[l, 2], 1)} for l in range(D)}
        if a.model == 'tiger':
            np.savez_compressed(ROOT / f"results/audit/h4_lp_tiger{a.tag}{('_valid' if a.split == 'valid' else '')}.npz", lp=np.stack(lps), ids=np.array([str(s['user_id']) for s in picks]))
    res['n_samples'] = len(picks)
    out = ROOT / f"results/audit/h4_mass_compare_{a.model}{a.tag}{('_valid' if a.split == 'valid' else '')}.json"
    out.write_text(json.dumps(res, indent=1))
    log.info(json.dumps({k: v if k in ('checkpoint', 'n_samples', 'calibration') else {m: round(x['value'], 4) for m, x in v.items()} for k, v in res.items()}, indent=1))
if __name__ == '__main__':
    main()
