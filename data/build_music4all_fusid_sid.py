import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
from genrec.models.fusid import FusIDFusionNet, fusid_loss, FusIDProductQuantizer
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
MODALITY_NAMES = ['tags', 'genres', 'lyrics', 'audio', 'cooccur']

class PairDataset(Dataset):

    def __init__(self, pair_scores: Dict[Tuple[str, str], float], track_to_row: Dict[str, int], n_items: int, neg_ratio: float=1.0, top_frac: float=0.5, seed: int=42):
        rng = random.Random(seed)
        sorted_pairs = sorted(pair_scores.items(), key=lambda kv: -kv[1])
        n_pos = max(1, int(len(sorted_pairs) * top_frac))
        pos_pairs = sorted_pairs[:n_pos]
        self.samples: List[Tuple[int, int, float]] = []
        for (a, b), _ in pos_pairs:
            ra, rb = (track_to_row.get(a), track_to_row.get(b))
            if ra is not None and rb is not None:
                self.samples.append((ra, rb, 1.0))
        n_neg = int(len(self.samples) * neg_ratio)
        pos_pair_set = {(a, b) for (a, b), _ in pair_scores.items()}
        for _ in range(n_neg):
            ia, ib = (rng.randrange(n_items), rng.randrange(n_items))
            self.samples.append((ia, ib, 0.0))
        rng.shuffle(self.samples)
        logger.info(f'[pairs] positive={len(pos_pairs)}, negative(sampled)={n_neg}, total={len(self.samples)}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def _standardize(x: torch.Tensor, clip: float=5.0) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp(min=1e-06)
    x = (x - mean) / std
    return x.clamp(min=-clip, max=clip)

def load_modality_tensors(fusid_dir: Path) -> Tuple[List[torch.Tensor], List[str]]:
    with open(fusid_dir / 'track_ids.json') as f:
        track_ids = json.load(f)
    tensors = [torch.load(fusid_dir / f'{name}.pt', weights_only=True).float() for name in MODALITY_NAMES]
    tensors = [_standardize(t) for t in tensors]
    for name, t in zip(MODALITY_NAMES, tensors):
        logger.info(f'[{name}] after standardization: mean={t.mean().item():.4f} std={t.std().item():.4f} max_abs={t.abs().max().item():.4f}')
    return (tensors, track_ids)

def train_fusion_net(modality_tensors: List[torch.Tensor], pair_scores: Dict[Tuple[str, str], float], track_to_row: Dict[str, int], device: torch.device, epochs: int, batch_size: int, n_codes: int, d: int, alpha: float, lr: float, no_reg_loss: bool, seed: int=42) -> FusIDFusionNet:
    torch.manual_seed(seed)
    concat_dim = sum((t.shape[1] for t in modality_tensors))
    net = FusIDFusionNet(concat_dim=concat_dim, n=n_codes, d=d).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    n_items = modality_tensors[0].shape[0]
    dataset = PairDataset(pair_scores, track_to_row, n_items)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    modality_tensors_dev = [t.to(device) for t in modality_tensors]
    for epoch in range(epochs):
        net.train()
        total_loss, total_cont, total_reg, n_batches = (0.0, 0.0, 0.0, 0)
        for ia, ib, y in loader:
            ia, ib, y = (ia.to(device), ib.to(device), y.to(device).float())
            feats_i = [t[ia] for t in modality_tensors_dev]
            feats_j = [t[ib] for t in modality_tensors_dev]
            E_i, E_i_pre = net(feats_i, return_pre_ln=True)
            E_j, E_j_pre = net(feats_j, return_pre_ln=True)
            alpha_eff = 0.0 if no_reg_loss else alpha
            out = fusid_loss(E_i, E_j, y, alpha=alpha_eff, E_i_reg=E_i_pre, E_j_reg=E_j_pre)
            optimizer.zero_grad()
            out['loss'].backward()
            optimizer.step()
            total_loss += out['loss'].item()
            total_cont += out['contrastive'].item()
            total_reg += out['reg'].item()
            n_batches += 1
        logger.info(f'Epoch {epoch} loss={total_loss / n_batches:.4f} cont={total_cont / n_batches:.4f} reg={total_reg / n_batches:.4f}')
    return net

@torch.no_grad()
def encode_all_items(net: FusIDFusionNet, modality_tensors: List[torch.Tensor], device: torch.device, batch_size: int=4096) -> np.ndarray:
    net.eval()
    n_items = modality_tensors[0].shape[0]
    out = []
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        feats = [t[start:end].to(device) for t in modality_tensors]
        E = net(feats)
        out.append(E.cpu().numpy())
    return np.concatenate(out, axis=0)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--fusid_dir', default='processed/fusid')
    p.add_argument('--n_codes', type=int, default=4)
    p.add_argument('--codebook_size', type=int, default=256)
    p.add_argument('--d', type=int, default=128)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.0005)
    p.add_argument('--alpha', type=float, default=0.2)
    p.add_argument('--no_reg_loss', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    processed_dir = ROOT / args.processed_dir
    fusid_dir = ROOT / args.fusid_dir
    out_path = processed_dir / 'index_fusid.json'
    if out_path.exists() and (not args.force):
        logger.info(f'{out_path} exists, skipping (use --force to recompute)')
        return
    device = torch.device(args.device)
    modality_tensors, track_ids = load_modality_tensors(fusid_dir)
    logger.info(f'Modality dims: {[t.shape[1] for t in modality_tensors]} (total {sum((t.shape[1] for t in modality_tensors))})')
    with open(fusid_dir / 'cooccurrence_pairs.pkl', 'rb') as f:
        import pickle
        pair_scores = pickle.load(f)
    track_to_row = {tid: i for i, tid in enumerate(track_ids)}
    epochs = 3 if args.fast else args.epochs
    net = train_fusion_net(modality_tensors, pair_scores, track_to_row, device, epochs=epochs, batch_size=args.batch_size, n_codes=args.n_codes, d=args.d, alpha=args.alpha, lr=args.lr, no_reg_loss=args.no_reg_loss)
    logger.info('Computing fused embeddings for all items')
    E_all = encode_all_items(net, modality_tensors, device)
    logger.info(f'Training product quantization (K={args.codebook_size}, n={args.n_codes})')
    pq = FusIDProductQuantizer(n=args.n_codes, codebook_size=args.codebook_size)
    pq.fit(E_all)
    codes = pq.assign(E_all)
    metrics = FusIDProductQuantizer.evaluate_sid_quality(codes)
    logger.info(f"SID quality: CUR={metrics['codebook_underutilization_rate']:.4f}, Cardinality={metrics['cardinality']}/{metrics['n_items']}, ConflictRate={metrics['conflict_rate']:.4f}")
    sid_index = {tid: codes[i].tolist() for i, tid in enumerate(track_ids)}
    with open(out_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved: {out_path} ({len(sid_index)} items)')
    metrics_path = processed_dir / 'fusid_sid_quality.json'
    with open(metrics_path, 'w') as f:
        json.dump({**metrics, 'no_reg_loss': args.no_reg_loss, 'alpha': args.alpha}, f, indent=2)
    logger.info(f'Saved: {metrics_path}')
if __name__ == '__main__':
    main()
