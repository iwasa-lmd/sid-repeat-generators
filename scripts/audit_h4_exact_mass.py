import argparse, json, logging, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np, torch, torch.nn.functional as F
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, load_model
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='music4all')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--n_samples', type=int, default=1000)
    p.add_argument('--stride', type=int, default=0)
    p.add_argument('--chunk', type=int, default=27000)
    a = p.parse_args()
    dev = torch.device('cuda')
    ds = Music4AllTIGERDataset(root=a.processed_dir, sid_type='content', train_test_split='test', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    model = load_model(str(ROOT / a.checkpoint), dev)
    model.eval()
    sid_of = {t: tuple((int(x) for x in s)) for t, s in ds.sid_index.items()}
    uniq = sorted(set(sid_of.values()))
    uidx = {s: i for i, s in enumerate(uniq)}
    U = torch.tensor(uniq, dtype=torch.long, device=dev)
    N = U.size(0)
    log.info(f'unique SIDs {N} of {len(sid_of)} items')
    labels = U + torch.arange(SEM_ID_DIM, device=dev).view(1, -1) * CODEBOOK_SIZE + 1
    dec_in = model.model._shift_right(labels)
    offsets = torch.arange(SEM_ID_DIM, device=dev) * CODEBOOK_SIZE + 1
    slice_idx = offsets.view(1, SEM_ID_DIM, 1) + torch.arange(CODEBOOK_SIZE, device=dev).view(1, 1, CODEBOOK_SIZE)
    step = a.stride or max(1, len(ds.samples) // a.n_samples)
    picks = ds.samples[::step][:a.n_samples]
    R = dict(mass_hist=[], top10_rep=[], top1_hist=[], top1_expl=[], hist_frac_items=[], truth_rep=[])
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for s in tqdm(picks, mininterval=30):
            b = tiger_eval_collate([s], CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
            ids = b['input_ids'].to(dev)
            am = b['attention_mask'].to(dev)
            enc = model.model.encoder(input_ids=ids, attention_mask=am)[0]
            lp = torch.empty(N, device=dev)
            for c0 in range(0, N, a.chunk):
                c1 = min(N, c0 + a.chunk)
                n = c1 - c0
                out = model.model(encoder_outputs=(enc.expand(n, -1, -1),), attention_mask=am.expand(n, -1), decoder_input_ids=dec_in[c0:c1])
                sl = out.logits.float().gather(-1, slice_idx.expand(n, -1, -1))
                l = F.log_softmax(sl, dim=-1)
                lp[c0:c1] = l.gather(-1, U[c0:c1].unsqueeze(-1)).squeeze(-1).sum(-1)
            hist = torch.zeros(N, dtype=torch.bool, device=dev)
            hs = [uidx[sid_of[t]] for t in s['user_history_set'] if t in sid_of]
            hist[torch.tensor(hs, device=dev)] = True
            pr = torch.softmax(lp, 0)
            R['mass_hist'].append(float(pr[hist].sum()))
            top = torch.topk(lp, 10).indices
            R['top10_rep'].append(float(hist[top].float().mean()))
            R['top1_hist'].append(float(pr[hist].max()))
            R['top1_expl'].append(float(pr[~hist].max()))
            R['hist_frac_items'].append(float(hist.float().mean()))
            R['truth_rep'].append(float(np.mean(s['is_repeat_flags'])))
    res = {k: float(np.mean(v)) for k, v in R.items()}
    res['n_samples'] = len(picks)
    res['top1_ratio_median'] = float(np.median(np.array(R['top1_hist']) / np.array(R['top1_expl'])))
    Path(ROOT / f'results/audit/h4_exact_mass_{a.tag}.json').write_text(json.dumps(res, indent=1))
    log.info(json.dumps(res, indent=1))
if __name__ == '__main__':
    main()
