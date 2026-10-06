import argparse
import pickle
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.models.sasrec import SASRec
from genrec.data.music4all_session import Music4AllSASRecDataset, music4all_sasrec_eval_collate, build_item_mapping
L_HISTORY, K_TARGET = (20, 10)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--top_k', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--splits', default='valid,test')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processed_dir = str(ROOT / args.processed_dir)
    with open(Path(processed_dir) / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    item_mapping = build_item_mapping(sessions, min_sessions=50, fast=False)
    del sessions
    vocab = np.empty(len(item_mapping) + 1, dtype=object)
    vocab[0] = ''
    for tid, iid in item_mapping.items():
        vocab[iid] = tid
    max_seq_len = L_HISTORY * K_TARGET
    model = SASRec(num_items=len(item_mapping), max_seq_len=max_seq_len, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(device)
    model.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device))
    model.eval()
    out_dir = ROOT / 'results/audit/t07'
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(','):
        ds = Music4AllSASRecDataset(root=processed_dir, train_test_split=split, l_history=L_HISTORY, k_target=K_TARGET, min_sessions=50, fast=False, max_users=None, item_mapping=item_mapping, n_test_sessions=10, n_valid_sessions=5, train_step=5)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=lambda b: music4all_sasrec_eval_collate(b, max_seq_len))
        ids, items, scores = ([], [], [])
        with torch.no_grad():
            for batch in tqdm(dl, desc=f'{args.tag}/{split}', mininterval=30):
                logits = model.predict_last_logits(batch['input_ids'].to(device)).float()
                logits[:, 0] = float('-inf')
                s, i = torch.topk(logits, args.top_k, dim=-1)
                ids.extend((str(u) for u in batch['user_ids']))
                items.append(i.cpu().numpy().astype(np.int32))
                scores.append(s.cpu().numpy().astype(np.float16))
        np.savez_compressed(out_dir / f'sasrec_scores_{args.tag}_{split}.npz', sample_ids=np.array(ids), vocab=vocab.astype(str), top_items=np.concatenate(items), top_scores=np.concatenate(scores))
        print(f'{args.tag}/{split}: {len(ids)} samples saved', flush=True)
if __name__ == '__main__':
    main()
