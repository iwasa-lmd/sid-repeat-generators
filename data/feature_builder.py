import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
logger = logging.getLogger(__name__)
DEFAULT_MODALITY_DIMS = {'mfcc': None, 'ivec': None, 'blf_spectral': 100, 'essentia': 50, 'lyrics_tfidf': 100, 'vad': 50, 'genres_tfidf': 100}

def _zscore_and_pca(df: pd.DataFrame, target_dim: Optional[int], name: str) -> np.ndarray:
    X = df.values.astype(np.float32)
    col_means = np.nanmean(X, axis=0)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    if target_dim is not None and target_dim < X.shape[1]:
        n_components = min(target_dim, X.shape[0] - 1, X.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        X = pca.fit_transform(X).astype(np.float32)
        logger.info(f'  PCA {name}: {df.shape[1]} → {X.shape[1]} dims (explained var: {pca.explained_variance_ratio_.sum():.3f})')
    else:
        X = X.astype(np.float32)
        logger.info(f'  {name}: {X.shape[1]} dims (no PCA)')
    return X

def build_content_embeddings(modalities: Dict[str, pd.DataFrame], modality_dims: Optional[Dict[str, Optional[int]]]=None, final_dim: Optional[int]=512, output_dir: str='processed', prefix: str='music4all') -> Tuple[torch.Tensor, List[str]]:
    if modality_dims is None:
        modality_dims = DEFAULT_MODALITY_DIMS
    track_ids = list(next(iter(modalities.values())).index)
    logger.info(f'Building content embeddings for {len(track_ids)} tracks')
    parts = []
    for name, df in modalities.items():
        target = modality_dims.get(name)
        X = _zscore_and_pca(df, target, name)
        parts.append(X)
    X_cat = np.concatenate(parts, axis=1)
    logger.info(f'Concatenated feature dim: {X_cat.shape[1]}')
    if final_dim is not None and final_dim < X_cat.shape[1]:
        n_components = min(final_dim, X_cat.shape[0] - 1, X_cat.shape[1])
        pca_final = PCA(n_components=n_components, random_state=42)
        X_cat = pca_final.fit_transform(X_cat).astype(np.float32)
        logger.info(f'Final PCA: → {X_cat.shape[1]} dims (explained var: {pca_final.explained_variance_ratio_.sum():.3f})')
    features = torch.from_numpy(X_cat)
    os.makedirs(output_dir, exist_ok=True)
    feat_path = os.path.join(output_dir, f'{prefix}_features.pt')
    ids_path = os.path.join(output_dir, f'{prefix}_track_ids.json')
    torch.save(features, feat_path)
    with open(ids_path, 'w') as f:
        json.dump(track_ids, f)
    logger.info(f'Saved features to {feat_path}  ({features.shape})')
    logger.info(f'Saved track IDs to {ids_path}')
    return (features, track_ids)

def load_content_embeddings(output_dir: str='processed', prefix: str='music4all') -> Tuple[torch.Tensor, List[str]]:
    feat_path = os.path.join(output_dir, f'{prefix}_features.pt')
    ids_path = os.path.join(output_dir, f'{prefix}_track_ids.json')
    features = torch.load(feat_path, weights_only=True)
    with open(ids_path) as f:
        track_ids = json.load(f)
    return (features, track_ids)
_RQVAE_DIR = os.path.join(os.path.dirname(__file__), '..', 'third_party', 'RQ-VAE-Recommender')

def _ensure_rqvae_in_path():
    abs_dir = str(Path(_RQVAE_DIR).resolve())
    if abs_dir not in sys.path:
        sys.path.insert(0, abs_dir)

class Music4AllItemData(torch.utils.data.Dataset):

    def __init__(self, features: torch.Tensor, track_ids: List[str], train_test_split: str='all', train_ratio: float=0.9):
        from data.schemas import SeqBatch
        self._SeqBatch = SeqBatch
        self.track_ids = track_ids
        self.track_id_to_idx = {tid: i for i, tid in enumerate(track_ids)}
        n = features.shape[0]
        split = int(n * train_ratio)
        if train_test_split == 'train':
            self.item_data = features[:split]
            self._offset = 0
        elif train_test_split == 'eval':
            self.item_data = features[split:]
            self._offset = split
        else:
            self.item_data = features
            self._offset = 0

    def __len__(self) -> int:
        return len(self.item_data)

    def __getitem__(self, idx):
        from data.schemas import SeqBatch
        if not isinstance(idx, torch.Tensor):
            idx = torch.tensor(idx)
        x = self.item_data[idx]
        return SeqBatch(user_ids=-1 * torch.ones_like(idx.squeeze()), ids=idx, ids_fut=-1 * torch.ones_like(idx.squeeze()), x=x, x_fut=-1 * torch.ones_like(idx.squeeze()), seq_mask=torch.ones_like(idx, dtype=torch.bool))
