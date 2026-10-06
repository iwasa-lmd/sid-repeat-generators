import argparse
import logging
import sys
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
    p.add_argument('--tag', required=True)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--batch_size', type=int, default=64)
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = Music4AllTIGERDataset(root=args.processed_dir, sid_type='content', train_test_split='test', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    model = load_model(str(ROOT / args.checkpoint), device)
    logger.info(f'{args.tag}: {len(ds.samples)} test samples')
    offsets = torch.arange(SEM_ID_DIM, device=device) * CODEBOOK_SIZE + 1
    slice_idx = offsets.view(1, SEM_ID_DIM, 1) + torch.arange(CODEBOOK_SIZE, device=device).view(1, 1, CODEBOOK_SIZE)
    sample_ids, target_ids, is_rep, logps, ranks = ([], [], [], [], [])
    c1_ids, c1_rows = ([], [])
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for bstart in tqdm(range(0, len(ds.samples), args.batch_size), mininterval=60):
            samples = ds.samples[bstart:bstart + args.batch_size]
            batch = tiger_eval_collate(samples, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            enc_h = model.model.encoder(input_ids=input_ids, attention_mask=attn)[0]
            labels, owner, first_of_sample = ([], [], [])
            for bi, s in enumerate(samples):
                first_of_sample.append(len(labels))
                for tid, sid, fl in zip(s['target_track_ids'], s['target_sids'], s['is_repeat_flags']):
                    labels.append([int(sid[j]) + j * CODEBOOK_SIZE + 1 for j in range(SEM_ID_DIM)])
                    owner.append(bi)
                    sample_ids.append(str(s['user_id']))
                    target_ids.append(tid)
                    is_rep.append(bool(fl))
            labels = torch.tensor(labels, dtype=torch.long, device=device)
            owner = torch.tensor(owner, dtype=torch.long, device=device)
            out = model.model(encoder_outputs=(enc_h[owner],), attention_mask=attn[owner], decoder_input_ids=model.model._shift_right(labels))
            n = labels.size(0)
            sl = out.logits.float().gather(-1, slice_idx.expand(n, -1, -1))
            logp = F.log_softmax(sl, dim=-1)
            true = (labels - offsets.view(1, SEM_ID_DIM)).unsqueeze(-1)
            lp_true = logp.gather(-1, true).squeeze(-1)
            rank = (logp > lp_true.unsqueeze(-1)).sum(-1) + 1
            logps.append(lp_true.cpu().numpy())
            ranks.append(rank.cpu().numpy().astype(np.int16))
            first = torch.tensor(first_of_sample, dtype=torch.long, device=device)
            c1_rows.append(logp[first, 0].exp().cpu().numpy().astype(np.float16))
            c1_ids.extend((str(s['user_id']) for s in samples))
    out_dir = ROOT / 'results/audit/t06'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{args.tag}_code_position.npz'
    np.savez_compressed(out_path, sample_ids=np.array(sample_ids), target_track_ids=np.array(target_ids), is_repeat=np.array(is_rep), logp=np.concatenate(logps), rank=np.concatenate(ranks), c1_sample_ids=np.array(c1_ids), c1_prob=np.concatenate(c1_rows))
    logger.info(f'saved {len(target_ids)} targets / {len(c1_ids)} samples -> {out_path}')
if __name__ == '__main__':
    main()
