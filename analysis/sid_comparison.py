import json
import logging
import os
import random
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from analysis.icc_analysis import permutation_test_icc, icc_summary_table
from analysis.exploration_region import run_exploration_analysis
logger = logging.getLogger(__name__)

def build_collab_embeddings(user_track_timestamps: Dict[int, Dict[str, List[float]]], track_ids: List[str], n_components: int=512, random_state: int=42) -> np.ndarray:
    import scipy.sparse as sp
    tid_to_idx = {tid: i for i, tid in enumerate(track_ids)}
    uid_to_idx: Dict[int, int] = {}
    rows, cols, data = ([], [], [])
    for uid, tracks in user_track_timestamps.items():
        if uid not in uid_to_idx:
            uid_to_idx[uid] = len(uid_to_idx)
        u_idx = uid_to_idx[uid]
        for tid, tss in tracks.items():
            t_idx = tid_to_idx.get(tid)
            if t_idx is None:
                continue
            rows.append(u_idx)
            cols.append(t_idx)
            data.append(float(len(tss)))
    n_users = len(uid_to_idx)
    n_tracks = len(track_ids)
    mat = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_tracks))
    logger.info(f'Co-occurrence matrix: {mat.shape}, nnz={mat.nnz}')
    if n_users < 2:
        raise ValueError(f'Cannot build collaborative embeddings: co-occurrence matrix has {n_users} user(s) (need ≥ 2). user_track_timestamps may be empty or no user tracks overlap with the {n_tracks} target track IDs.')
    svd = TruncatedSVD(n_components=max(1, min(n_components, min(mat.shape) - 1)), random_state=random_state)
    track_embs = svd.fit_transform(mat.T)
    track_embs = normalize(track_embs, norm='l2')
    logger.info(f'SVD explained variance: {svd.explained_variance_ratio_.sum():.3f} ({n_components} components)')
    return track_embs.astype(np.float32)

def train_rqvae_on_embeddings(embeddings: np.ndarray, track_ids: List[str], output_path: str, n_layers: int=4, codebook_size: int=256, code_dim: int=32, iterations: int=100000, batch_size: int=1024, learning_rate: float=0.001, device: str='cpu', seed: int=42) -> Dict[str, List[int]]:
    import sys
    rqvae_dir = os.path.join(os.path.dirname(__file__), '..', 'third_party', 'RQ-VAE-Recommender')
    rqvae_dir = os.path.abspath(rqvae_dir)
    if rqvae_dir not in sys.path:
        sys.path.insert(0, rqvae_dir)
    import torch
    from torch.optim import AdamW

    def _noop_compile(fn=None, **kwargs):
        if fn is None:
            return lambda f: f
        return fn
    _orig_compile = torch.compile
    torch.compile = _noop_compile
    try:
        from modules.rqvae import RqVae
        from modules.quantize import QuantizeForwardMode
    finally:
        torch.compile = _orig_compile
        sys.modules.pop('modules.rqvae', None)
    torch.manual_seed(seed)
    np.random.seed(seed)
    input_dim = embeddings.shape[1]
    hidden_dims = [512, 256, 128] if input_dim >= 512 else [256, 128, 64]
    hidden_dims = [min(h, input_dim) for h in hidden_dims]
    model = RqVae(input_dim=input_dim, embed_dim=code_dim, hidden_dims=hidden_dims, codebook_size=codebook_size, codebook_kmeans_init=True, codebook_normalize=False, codebook_sim_vq=False, codebook_mode=QuantizeForwardMode.STE, n_layers=n_layers, n_cat_features=0, commitment_weight=0.25).to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    X = torch.from_numpy(embeddings).float().to(device)
    n = X.shape[0]
    model.eval()
    with torch.no_grad():
        init_x = X[:min(20000, n)]
        from data.schemas import SeqBatch
        init_batch = SeqBatch(user_ids=torch.zeros(len(init_x), dtype=torch.long, device=device), ids=torch.arange(len(init_x), device=device), ids_fut=torch.zeros(len(init_x), dtype=torch.long, device=device), x=init_x, x_fut=torch.zeros_like(init_x), seq_mask=torch.ones(len(init_x), dtype=torch.bool, device=device))
        model(init_batch, gumbel_t=0.2)
    model.train()
    gumbel_t = 0.2
    for step in range(iterations):
        idx = torch.randperm(n, device=device)[:batch_size]
        x_batch = X[idx]
        batch = SeqBatch(user_ids=torch.zeros(len(x_batch), dtype=torch.long, device=device), ids=idx, ids_fut=torch.zeros(len(x_batch), dtype=torch.long, device=device), x=x_batch, x_fut=torch.zeros_like(x_batch), seq_mask=torch.ones(len(x_batch), dtype=torch.bool, device=device))
        optimizer.zero_grad()
        out = model(batch, gumbel_t=gumbel_t)
        out.loss.backward()
        optimizer.step()
        if (step + 1) % 5000 == 0:
            logger.info(f'  Step {step + 1}/{iterations} loss={out.loss.item():.4f}')
    model.eval()
    sid_index: Dict[str, List[int]] = {}
    with torch.no_grad():
        for start in range(0, n, 512):
            x_chunk = X[start:start + 512]
            codes = model.get_semantic_ids(x_chunk, gumbel_t=0.001).sem_ids
            for i, codes_i in enumerate(codes):
                tid = track_ids[start + i]
                sid_index[tid] = codes_i.cpu().tolist()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved SID index to {output_path} ({len(sid_index)} tracks)')
    return sid_index

def build_random_sid(track_ids: List[str], n_layers: int=4, codebook_size: int=256, output_path: str='processed/index_random.json', seed: int=42) -> Dict[str, List[int]]:
    rng = np.random.default_rng(seed)
    sid_index: Dict[str, List[int]] = {}
    for tid in track_ids:
        sid_index[tid] = rng.integers(0, codebook_size, size=n_layers).tolist()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved random SID to {output_path}')
    return sid_index

def run_sid_comparison(sid_indices: Dict[str, Dict[str, List[int]]], item_fam_all: Dict[int, Dict[str, float]], first_listen_events: List[Tuple[int, str, float]], user_track_timestamps: Dict[int, Dict[str, List[float]]], granularity: int, n_permutations: int=500, output_dir: str='results') -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for sid_label, sid_index in sid_indices.items():
        logger.info(f'=== Comparing SID: {sid_label} ===')
        icc_res = permutation_test_icc(item_fam_all, sid_index, granularity=granularity, n_permutations=n_permutations)
        explore_res = run_exploration_analysis(first_listen_events, sid_index, user_track_timestamps, granularity=granularity, output_dir=output_dir, sid_label=sid_label)
        rows.append({'SID type': sid_label, 'ICC (observed)': round(icc_res['observed_icc'], 4), 'ICC ± std': round(icc_res['observed_std'], 4), 'Null ICC': round(icc_res['null_mean'], 4), 'ICC p-value': round(icc_res['p_value'], 4), 'KS p-value': round(explore_res.get('ks_test', {}).get('p_value', float('nan')), 4), 'KL div': round(explore_res.get('kl_divergence', float('nan')), 4), 'Mean fam pct': round(explore_res.get('mean_percentile', float('nan')), 4), 'n users (ICC)': icc_res['n_users']})
    df = pd.DataFrame(rows)
    out_path = os.path.join(output_dir, 'sid_comparison_table.csv')
    df.to_csv(out_path, index=False)
    logger.info(f'Saved SID comparison table to {out_path}')
    print('\n=== SID Comparison (RQ-P4) ===')
    print(df.to_string(index=False))
    return df
