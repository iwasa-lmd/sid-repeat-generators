import argparse, json, logging, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, load_model
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='music4all')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--out_suffix', default='')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--max_samples', type=int, default=0)
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = Music4AllTIGERDataset(root=args.processed_dir, sid_type='content', train_test_split='test', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    model = load_model(str(ROOT / args.checkpoint), device)
    sid_of = {t: np.asarray(s, dtype=np.int64) for t, s in ds.sid_index.items()}
    samples_all = ds.samples[:args.max_samples] if args.max_samples else ds.samples
    offsets = torch.arange(SEM_ID_DIM, device=device) * CODEBOOK_SIZE + 1
    slice_idx = offsets.view(1, SEM_ID_DIM, 1) + torch.arange(CODEBOOK_SIZE, device=device).view(1, 1, CODEBOOK_SIZE)
    acc = {k: np.zeros((SEM_ID_DIM, 3)) for k in ('all', 'repeat', 'explore')}
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for b0 in tqdm(range(0, len(samples_all), args.batch_size), mininterval=60):
            samples = samples_all[b0:b0 + args.batch_size]
            batch = tiger_eval_collate(samples, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            enc_h = model.model.encoder(input_ids=input_ids, attention_mask=attn)[0]
            labels, owner, meta = ([], [], [])
            for bi, s in enumerate(samples):
                H = np.stack([sid_of[t] for t in s['user_history_set'] if t in sid_of])
                for sid, fl in zip(s['target_sids'], s['is_repeat_flags']):
                    labels.append([int(sid[j]) + j * CODEBOOK_SIZE + 1 for j in range(SEM_ID_DIM)])
                    owner.append(bi)
                    meta.append((H, np.asarray(sid[:SEM_ID_DIM]), bool(fl)))
            labels_t = torch.tensor(labels, dtype=torch.long, device=device)
            owner_t = torch.tensor(owner, dtype=torch.long, device=device)
            out = model.model(encoder_outputs=(enc_h[owner_t],), attention_mask=attn[owner_t], decoder_input_ids=model.model._shift_right(labels_t))
            n = labels_t.size(0)
            prob = F.softmax(out.logits.float().gather(-1, slice_idx.expand(n, -1, -1)), dim=-1).cpu().numpy()
            for i, (H, tsid, fl) in enumerate(meta):
                sel = np.ones(len(H), dtype=bool)
                for l in range(SEM_ID_DIM):
                    if not sel.any():
                        break
                    nxt = np.unique(H[sel, l])
                    m = float(prob[i, l, nxt].sum())
                    y = float(np.any(nxt == tsid[l]))
                    for k in ('all', 'repeat' if fl else 'explore'):
                        acc[k][l] += (m, y, 1.0)
                    sel = sel & (H[:, l] == tsid[l])
    res = {}
    for k, a in acc.items():
        res[k] = {f'c{l + 1}': {'model_mass_on_history': a[l, 0] / max(a[l, 2], 1), 'target_on_history': a[l, 1] / max(a[l, 2], 1), 'n': int(a[l, 2])} for l in range(SEM_ID_DIM)}
    out_path = ROOT / f'results/audit/h4_completion_{args.tag}{args.out_suffix}.json'
    out_path.write_text(json.dumps(res, indent=1))
    logger.info(f'saved {out_path}')
    for l in range(SEM_ID_DIM):
        r = res['all'][f'c{l + 1}']
        logger.info(f"c{l + 1}: model {r['model_mass_on_history']:.3f} vs target {r['target_on_history']:.3f} (n={r['n']})")
if __name__ == '__main__':
    main()
