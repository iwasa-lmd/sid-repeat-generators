import argparse
import logging
import pickle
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
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--split', choices=['test', 'valid'], default='test')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--max_hist_items', type=int, default=200)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = Music4AllTIGERDataset(root=args.processed_dir, sid_type='content', train_test_split=args.split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    sid_index = ds.sid_index
    model = load_model(str(ROOT / args.checkpoint), device)
    logger.info(f'test samples: {len(ds.samples)}')

    def enc_target(tid):
        sid = sid_index.get(tid)
        if sid is None:
            return None
        return [int(sid[j]) + j * CODEBOOK_SIZE + 1 for j in range(SEM_ID_DIM)]
    out_scores = {}
    order = list(range(len(ds.samples)))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for bstart in tqdm(range(0, len(order), args.batch_size), mininterval=30):
            idxs = order[bstart:bstart + args.batch_size]
            samples = [ds.samples[i] for i in idxs]
            batch = tiger_eval_collate(samples, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            enc = model.model.encoder(input_ids=input_ids, attention_mask=attn)
            enc_h = enc[0]
            for bi, s in enumerate(samples):
                hist = list(dict.fromkeys(s.get('history_track_ids', [])))[:args.max_hist_items]
                tgts, keep = ([], [])
                for tid in hist:
                    et = enc_target(tid)
                    if et is not None:
                        tgts.append(et)
                        keep.append(tid)
                if not tgts:
                    out_scores[s['user_id']] = {}
                    continue
                N = len(tgts)
                labels = torch.tensor(tgts, dtype=torch.long, device=device)
                dec_in = model.model._shift_right(labels)
                eh = enc_h[bi:bi + 1].expand(N, -1, -1)
                am = attn[bi:bi + 1].expand(N, -1)
                out = model.model(encoder_outputs=(eh,), attention_mask=am, decoder_input_ids=dec_in)
                logp = F.log_softmax(out.logits.float(), dim=-1)
                gathered = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                scores = gathered.sum(-1).cpu().numpy()
                out_scores[s['user_id']] = {t: float(v) for t, v in zip(keep, scores)}
    out_path = ROOT / (args.out or f'results/diag_bigram_explore/tiger_repeat_scores_{args.split}.pkl')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(out_scores, f)
    n_items = sum((len(v) for v in out_scores.values()))
    logger.info(f'saved {len(out_scores)} samples, {n_items} item-scores -> {out_path}')
if __name__ == '__main__':
    main()
