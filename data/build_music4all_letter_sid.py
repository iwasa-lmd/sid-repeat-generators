import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
LETTER_RQVAE_DIR = ROOT / 'LETTER' / 'RQ-VAE'
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
N_LAYERS = 4
CODEBOOK_SIZE = 256
E_DIM = 32
PREFIXES = ['<a_{}>', '<b_{}>', '<c_{}>', '<d_{}>']

def _disable_joblib_memmap():
    import joblib
    import k_means_constrained.k_means_constrained_ as _kmc_mod
    if getattr(_kmc_mod.Parallel, '_no_memmap_patched', False):
        return
    _RealParallel = _kmc_mod.Parallel

    class _NoMemmapParallel(_RealParallel):
        _no_memmap_patched = True

        def __init__(self, *args, **kwargs):
            kwargs.setdefault('max_nbytes', None)
            super().__init__(*args, **kwargs)
    _kmc_mod.Parallel = _NoMemmapParallel

def _import_letter_rqvae():
    if str(LETTER_RQVAE_DIR) not in sys.path:
        sys.path.insert(0, str(LETTER_RQVAE_DIR))
    from models.rqvae import RQVAE
    from models.vq import VectorQuantizer
    _disable_joblib_memmap()

    def _patched_constrained_km(self, data, n_clusters=10):
        from k_means_constrained import KMeansConstrained
        x = data.cpu().detach().numpy() if hasattr(data, 'cpu') else data
        x = np.ascontiguousarray(x, dtype=np.float64).copy()
        n_samples = len(x)
        size_min = max(1, min(n_samples // (n_clusters * 2), 50))
        size_max = max(size_min * 4, -(-n_samples // n_clusters) + 1)
        clf = KMeansConstrained(n_clusters=n_clusters, size_min=size_min, size_max=size_max, max_iter=10, n_init=10, n_jobs=10, verbose=False)
        clf.fit(x)
        t_centers = torch.from_numpy(clf.cluster_centers_)
        t_labels = torch.from_numpy(clf.labels_).tolist()
        return (t_centers, t_labels)
    VectorQuantizer.constrained_km = _patched_constrained_km

    def _patched_diversity_loss_main_entry(self, x, x_q, indices, labels):
        indices_np = indices.detach().cpu().numpy()
        indices_cluster = [labels[i] for i in indices_np]
        target_numbers = list(range(10))
        indices_list = {t: [i for i, num in enumerate(labels) if num == t] for t in target_numbers}
        emb = self.embedding.weight
        pos_list = [indices_list[c] for c in indices_cluster]
        pos_sample = []
        for idx, pos in enumerate(pos_list):
            cur = int(indices_np[idx])
            choices = [p for p in pos if p != cur]
            pos_sample.append(random.choice(choices) if choices else cur)
        y_true = torch.tensor(pos_sample, device=x_q.device, dtype=torch.long)
        sim = torch.matmul(x_q, emb.t())
        self_idx = torch.from_numpy(indices_np).to(x_q.device, dtype=torch.long)
        sim_self = torch.zeros_like(sim)
        sim_self.scatter_(1, self_idx.unsqueeze(1), 1000000000000.0)
        sim = sim - sim_self
        return F.cross_entropy(sim, y_true)
    VectorQuantizer.diversity_loss_main_entry = _patched_diversity_loss_main_entry
    return RQVAE

def _constrained_km(data: np.ndarray, n_clusters: int=10):
    from k_means_constrained import KMeansConstrained
    _disable_joblib_memmap()
    data = np.ascontiguousarray(data, dtype=np.float64).copy()
    n_samples = len(data)
    size_min = max(1, min(n_samples // (n_clusters * 2), 50))
    size_max = max(size_min * 4, -(-n_samples // n_clusters) + 1)
    clf = KMeansConstrained(n_clusters=n_clusters, size_min=size_min, size_max=size_max, max_iter=10, n_init=10, n_jobs=10, verbose=False)
    clf.fit(data)
    return clf.labels_.tolist()

def load_content_features(processed_dir: Path, feat_filename: str='music4all_features.pt', track_ids_filename: str='music4all_track_ids.json') -> Tuple[torch.Tensor, List[str]]:
    features = torch.load(processed_dir / feat_filename, weights_only=False)
    with open(processed_dir / track_ids_filename) as f:
        track_ids = json.load(f)
    assert features.shape[0] == len(track_ids), f'features/track_ids count mismatch: {features.shape[0]} vs {len(track_ids)}'
    return (features.float(), track_ids)

def build_cf_embeddings(processed_dir: Path, track_ids: List[str], device: str, fast: bool=False, n_test_sessions: int=10, n_valid_sessions: int=5) -> Tuple[np.ndarray, np.ndarray]:
    import pickle
    from genrec.data.music4all_session import build_item_mapping, build_train_only_sessions
    from analysis.lightgcn import build_lightgcn_embeddings
    with open(processed_dir / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    user_sessions = build_train_only_sessions(user_sessions, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions)
    item_mapping = build_item_mapping(user_sessions, min_sessions=50, fast=fast)
    logger.info(f'[cf] item_mapping coverage: {len(item_mapping):,} / {len(track_ids):,} tracks')
    lg_emb = build_lightgcn_embeddings(user_sessions, item_mapping, embed_dim=E_DIM, epochs=3 if fast else 30, device=device)
    id_to_track = {v: k for k, v in item_mapping.items()}
    track_to_cf = {id_to_track[iid]: emb for iid, emb in lg_emb.items()}
    N = len(track_ids)
    cf_emb_full = np.zeros((N, E_DIM), dtype=np.float32)
    cf_mask = np.zeros(N, dtype=bool)
    for i, tid in enumerate(track_ids):
        emb = track_to_cf.get(tid)
        if emb is not None:
            cf_emb_full[i] = emb
            cf_mask[i] = True
    logger.info(f'[cf] final coverage: {cf_mask.sum():,} / {N:,} tracks ({100 * cf_mask.mean():.1f}%)')
    return (cf_emb_full, cf_mask)

def train_letter_rqvae(features: torch.Tensor, cf_emb: np.ndarray, cf_mask: np.ndarray, device: torch.device, epochs: int, batch_size: int, alpha: float, beta: float, lr: float=0.001, weight_decay: float=0.0001, seed: int=42, layers: List[int]=None):
    RQVAE = _import_letter_rqvae()
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed)
    np.random.seed(seed)
    input_dim = features.shape[1]
    if layers is None:
        layers = [2048, 1024, 512, 256, 128, 64]
    logger.info(f'RQ-VAE encoder layers: {input_dim} -> {layers} -> {E_DIM}')
    model = RQVAE(in_dim=input_dim, num_emb_list=[CODEBOOK_SIZE] * N_LAYERS, e_dim=E_DIM, layers=layers, dropout_prob=0.0, bn=False, loss_type='mse', quant_loss_weight=1.0, kmeans_init=True, kmeans_iters=100, sk_epsilons=[0.0, 0.0, 0.0, 0.003], sk_iters=50, alpha=alpha, beta=beta, n_clusters=10, sample_strategy='all', cf_embedding=cf_emb).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    cf_mask_t = torch.from_numpy(cf_mask)
    dataset = TensorDataset(features, torch.arange(len(features)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    logger.info('Initializing codebook via constrained k-means ...')
    model.eval()
    with torch.no_grad():
        model.vq_initialization(features.to(device))
    labels: Dict[str, List[int]] = {str(i): [] for i in range(N_LAYERS)}
    logger.info(f'Training LETTER RQ-VAE on {device} | items={len(features):,}, dim={input_dim}, epochs={epochs}, alpha={alpha}, beta={beta}')
    for epoch in range(epochs):
        model.train()
        for idx, layer in enumerate(model.rq.vq_layers):
            emb = layer.embedding.weight.detach().cpu().numpy()
            labels[str(idx)] = _constrained_km(emb, n_clusters=10)
        total_loss = total_recon = total_cf = total_quant = 0.0
        n_batches = 0
        for batch_x, batch_idx in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            out, rq_loss, _indices, dense_out = model(batch_x, labels, use_sk=True)
            recon_loss = F.mse_loss(out, batch_x, reduction='mean')
            rqvae_n_diversity_loss = recon_loss + model.quant_loss_weight * rq_loss
            m = cf_mask_t[batch_idx]
            if m.sum() >= 2:
                cf_emb_batch = torch.from_numpy(model.cf_embedding[batch_idx.numpy()]).to(device)
                cf_loss = model.CF_loss(dense_out[m], cf_emb_batch[m])
            else:
                cf_loss = torch.tensor(0.0, device=device)
            loss = rqvae_n_diversity_loss + alpha * cf_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_cf += cf_loss.item()
            total_quant += rq_loss.item()
            n_batches += 1
        if (epoch + 1) % max(1, epochs // 20) == 0 or epoch == 0:
            logger.info(f'  Epoch {epoch + 1:4d}/{epochs} loss={total_loss / n_batches:.4f} recon={total_recon / n_batches:.4f} cf={total_cf / n_batches:.4f} quant={total_quant / n_batches:.4f}')
    return (model, labels)

@torch.no_grad()
def build_sid_index(model, labels: Dict[str, List[int]], features: torch.Tensor, track_ids: List[str], device: torch.device, batch_size: int=2048) -> Dict[str, List[int]]:
    from torch.utils.data import DataLoader, TensorDataset
    model.eval()
    dataset = TensorDataset(features, torch.arange(len(features)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_indices: List[List[int]] = [None] * len(features)
    for batch_x, batch_idx in loader:
        batch_x = batch_x.to(device)
        indices = model.get_indices(batch_x, labels, use_sk=False)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for pos, idx_row in zip(batch_idx.tolist(), indices):
            all_indices[pos] = [int(v) for v in idx_row]

    def code_str(row: List[int]) -> str:
        return '-'.join((str(v) for v in row))
    all_codes = [code_str(row) for row in all_indices]
    n_unique = len(set(all_codes))
    logger.info(f'Initial collision rate: {(len(all_codes) - n_unique) / len(all_codes):.4f} ({n_unique:,} unique / {len(all_codes):,} items)')
    for layer in model.rq.vq_layers[:-1]:
        layer.sk_epsilon = 0.0
    if model.rq.vq_layers[-1].sk_epsilon == 0.0:
        model.rq.vq_layers[-1].sk_epsilon = 0.003
    from collections import defaultdict
    for attempt in range(20):
        code_to_items = defaultdict(list)
        for i, c in enumerate(all_codes):
            code_to_items[c].append(i)
        collision_groups = [ids for ids in code_to_items.values() if len(ids) > 1]
        if not collision_groups:
            break
        n_collisions = sum((len(g) for g in collision_groups))
        logger.info(f'  collision resolve attempt {attempt + 1}: {len(collision_groups)} groups, {n_collisions} items')
        for group in collision_groups:
            x = features[group].to(device)
            indices = model.get_indices(x, labels, use_sk=True)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            for item_pos, idx_row in zip(group, indices):
                row = [int(v) for v in idx_row]
                all_indices[item_pos] = row
                all_codes[item_pos] = code_str(row)
    n_unique = len(set(all_codes))
    logger.info(f'Final collision rate: {(len(all_codes) - n_unique) / len(all_codes):.4f} ({n_unique:,} unique / {len(all_codes):,} items)')
    return {tid: all_indices[i] for i, tid in enumerate(track_ids)}

def report_codebook_usage(sid_index: Dict[str, List[int]]) -> None:
    for level in range(N_LAYERS):
        used = len(set((codes[level] for codes in sid_index.values())))
        logger.info(f'  Level {level} codebook usage: {used}/{CODEBOOK_SIZE} ({100 * used / CODEBOOK_SIZE:.1f}%)')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--feat_filename', default='music4all_features.pt')
    p.add_argument('--track_ids_filename', default='music4all_track_ids.json')
    p.add_argument('--alpha', type=float, default=0.01)
    p.add_argument('--beta', type=float, default=0.0001)
    p.add_argument('--layers', default=None)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--n_test_sessions', type=int, default=10)
    p.add_argument('--n_valid_sessions', type=int, default=5)
    args = p.parse_args()
    processed_dir = ROOT / args.processed_dir
    out_path = processed_dir / 'index_letter.json'
    if out_path.exists() and (not args.force):
        logger.info(f'{out_path} exists, skipping (use --force to recompute)')
        return
    device = torch.device(args.device)
    features, track_ids = load_content_features(processed_dir, feat_filename=args.feat_filename, track_ids_filename=args.track_ids_filename)
    cf_emb, cf_mask = build_cf_embeddings(processed_dir, track_ids, args.device, fast=args.fast, n_test_sessions=args.n_test_sessions, n_valid_sessions=args.n_valid_sessions)
    if args.fast:
        features = features[:2000]
        track_ids = track_ids[:2000]
        cf_emb = cf_emb[:2000]
        cf_mask = cf_mask[:2000]
    epochs = 5 if args.fast else args.epochs
    layers = [int(x) for x in args.layers.split(',')] if args.layers else None
    model, labels = train_letter_rqvae(features, cf_emb, cf_mask, device, epochs=epochs, batch_size=args.batch_size, alpha=args.alpha, beta=args.beta, layers=layers)
    sid_index = build_sid_index(model, labels, features, track_ids, device)
    report_codebook_usage(sid_index)
    with open(out_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved index_letter.json → {out_path} ({len(sid_index):,} items)')
if __name__ == '__main__':
    main()
