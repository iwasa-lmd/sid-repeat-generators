from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class FusIDFusionNet(nn.Module):

    def __init__(self, concat_dim: int, n: int=4, d: int=128, hidden_dim: int=2048):
        super().__init__()
        self.n = n
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(concat_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n * d))
        self.layer_norm = nn.LayerNorm(d)

    def forward(self, modality_features: List[torch.Tensor], return_pre_ln: bool=False):
        x = torch.cat(modality_features, dim=-1)
        pre_ln = self.mlp(x).view(-1, self.n, self.d)
        post_ln = self.layer_norm(pre_ln)
        if return_pre_ln:
            return (post_ln, pre_ln)
        return post_ln

def contrastive_loss(E_i: torch.Tensor, E_j: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    Ei_flat = E_i.reshape(E_i.size(0), -1)
    Ej_flat = E_j.reshape(E_j.size(0), -1)
    D = torch.norm(Ei_flat - Ej_flat, p=2, dim=-1)
    target = torch.abs(1.0 - y)
    return F.mse_loss(D, target)

def covariance_loss(E: torch.Tensor) -> torch.Tensor:
    B, n, d = E.shape
    E_centered = E - E.mean(dim=0, keepdim=True)
    total = E.new_zeros(())
    n_pairs = 0
    for i in range(n):
        for j in range(n):
            if i >= j:
                continue
            cov = E_centered[:, i, :].T @ E_centered[:, j, :] / max(B - 1, 1)
            total = total + (cov ** 2).sum() / d
            n_pairs += 1
    if n_pairs == 0:
        return E.new_zeros(())
    return 2.0 / (n * (n - 1)) * total

def variance_loss(E: torch.Tensor, gamma: float=1.0, eps: float=0.0001) -> torch.Tensor:
    B, n, d = E.shape
    flat = E.reshape(B, n * d)
    std = torch.sqrt(flat.var(dim=0, unbiased=True) + eps)
    return torch.mean(F.relu(gamma - std))

def fusid_loss(E_i: torch.Tensor, E_j: torch.Tensor, y: torch.Tensor, alpha: float=0.2, E_i_reg: torch.Tensor=None, E_j_reg: torch.Tensor=None) -> Dict[str, torch.Tensor]:
    if E_i_reg is None:
        E_i_reg = E_i
    if E_j_reg is None:
        E_j_reg = E_j
    l_cont = contrastive_loss(E_i, E_j, y)
    l_cov = covariance_loss(E_i_reg) + covariance_loss(E_j_reg)
    l_var = variance_loss(E_i_reg) + variance_loss(E_j_reg)
    l_reg = l_cov + l_var
    total = l_cont + alpha * l_reg
    return {'loss': total, 'contrastive': l_cont, 'cov': l_cov, 'var': l_var, 'reg': l_reg}

class FusIDProductQuantizer:

    def __init__(self, n: int=4, codebook_size: int=256, seed: int=42):
        self.n = n
        self.codebook_size = codebook_size
        self.seed = seed
        self.kmeans_models = None

    def fit(self, E: np.ndarray) -> None:
        from sklearn.cluster import MiniBatchKMeans
        self.kmeans_models = []
        for i in range(self.n):
            km = MiniBatchKMeans(n_clusters=self.codebook_size, random_state=self.seed, n_init='auto', batch_size=4096)
            km.fit(E[:, i, :])
            self.kmeans_models.append(km)

    def assign(self, E: np.ndarray) -> np.ndarray:
        assert self.kmeans_models is not None, 'call fit() first'
        codes = np.zeros((E.shape[0], self.n), dtype=np.int64)
        for i, km in enumerate(self.kmeans_models):
            codes[:, i] = km.predict(E[:, i, :])
        return codes

    @staticmethod
    def evaluate_sid_quality(codes: np.ndarray) -> Dict[str, float]:
        n_items, n = codes.shape
        codebook_size = int(codes.max()) + 1 if n_items > 0 else 0
        cur_per_position = []
        for i in range(n):
            used = len(set(codes[:, i].tolist()))
            cur_per_position.append(1.0 - used / codebook_size if codebook_size > 0 else 0.0)
        cur = float(np.mean(cur_per_position)) if cur_per_position else 0.0
        unique_sids = {tuple(row) for row in codes}
        cardinality = len(unique_sids)
        from collections import Counter
        sid_counts = Counter((tuple(row) for row in codes))
        n_conflicted = sum((c for c in sid_counts.values() if c > 1))
        conflict_rate = n_conflicted / n_items if n_items > 0 else 0.0
        return {'codebook_underutilization_rate': cur, 'cardinality': cardinality, 'conflict_rate': conflict_rate, 'n_items': n_items}
