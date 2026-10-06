import logging
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
logger = logging.getLogger(__name__)

class LightGCN(nn.Module):

    def __init__(self, n_users: int, n_items: int, embed_dim: int, n_layers: int, a_hat: torch.Tensor):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.register_buffer('a_hat_indices', a_hat.indices())
        self.register_buffer('a_hat_values', a_hat.values())
        self.a_hat_size = a_hat.size()
        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.item_embedding = nn.Embedding(n_items, embed_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def _a_hat(self) -> torch.Tensor:
        return torch.sparse_coo_tensor(self.a_hat_indices, self.a_hat_values, self.a_hat_size).coalesce()

    def propagate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        a_hat = self._a_hat()
        e0 = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        embs = [e0]
        e = e0
        for _ in range(self.n_layers):
            e = torch.sparse.mm(a_hat, e)
            embs.append(e)
        e_final = torch.stack(embs, dim=0).mean(dim=0)
        return (e_final[:self.n_users], e_final[self.n_users:])

    def bpr_loss(self, users: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor, l2_reg: float) -> torch.Tensor:
        user_final, item_final = self.propagate()
        u = user_final[users]
        pos = item_final[pos_items]
        neg = item_final[neg_items]
        pos_scores = (u * pos).sum(-1)
        neg_scores = (u * neg).sum(-1)
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        reg = (self.user_embedding(users).pow(2).sum() + self.item_embedding(pos_items).pow(2).sum() + self.item_embedding(neg_items).pow(2).sum()) / users.shape[0]
        return loss + l2_reg * reg

def _build_normalized_adjacency(edges: np.ndarray, n_users: int, n_items: int) -> torch.Tensor:
    import scipy.sparse as sp
    rows = edges[:, 0]
    cols = edges[:, 1]
    data = np.ones(len(edges), dtype=np.float32)
    R = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
    n = n_users + n_items
    A = sp.bmat([[None, R], [R.T, None]], format='csr')
    deg = np.asarray(A.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0
    d_inv_sqrt = np.power(deg, -0.5)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    a_hat = (D_inv_sqrt @ A @ D_inv_sqrt).tocoo()
    indices = torch.from_numpy(np.vstack([a_hat.row, a_hat.col])).long()
    values = torch.from_numpy(a_hat.data).float()
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()

def build_lightgcn_embeddings(user_sessions: Dict, item_mapping: Dict[str, int], embed_dim: int=512, n_layers: int=3, epochs: int=30, batch_size: int=8192, learning_rate: float=0.001, weight_decay: float=0.0001, max_grad_norm: float=1.0, min_sessions: int=50, device: str='cuda', seed: int=42) -> Dict[int, np.ndarray]:
    if device == 'cuda' and (not torch.cuda.is_available()):
        logger.warning('[lightgcn] CUDA not available, falling back to CPU')
        device = 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    qualifying_uids = sorted((uid for uid, sessions in user_sessions.items() if len(sessions) >= min_sessions))
    uid_to_idx = {uid: i for i, uid in enumerate(qualifying_uids)}
    n_users = len(uid_to_idx)
    n_items = len(item_mapping)
    edge_set = set()
    for uid in qualifying_uids:
        u_idx = uid_to_idx[uid]
        for sess in user_sessions[uid]:
            for tid in sess['track_ids']:
                item_id = item_mapping.get(tid)
                if item_id is None:
                    continue
                edge_set.add((u_idx, item_id - 1))
    edges = np.array(sorted(edge_set), dtype=np.int64)
    logger.info(f'[lightgcn] users={n_users}, items={n_items}, edges={len(edges)}')
    a_hat = _build_normalized_adjacency(edges, n_users, n_items).to(device)
    model = LightGCN(n_users, n_items, embed_dim, n_layers, a_hat).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    n_edges = len(edges)
    for epoch in range(epochs):
        perm = np.random.permutation(n_edges)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_edges, batch_size):
            batch = edges[perm[start:start + batch_size]]
            users_b = torch.from_numpy(batch[:, 0]).long().to(device)
            pos_b = torch.from_numpy(batch[:, 1]).long().to(device)
            neg_b = torch.randint(0, n_items, (len(batch),), device=device)
            optimizer.zero_grad()
            loss = model.bpr_loss(users_b, pos_b, neg_b, weight_decay)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        logger.info(f'[lightgcn] epoch {epoch} loss={epoch_loss / n_batches:.4f}')
    model.eval()
    with torch.no_grad():
        _, item_final = model.propagate()
        item_final = item_final.cpu().numpy()
    from sklearn.preprocessing import normalize
    item_final = normalize(item_final, norm='l2').astype(np.float32)
    return {item_id: item_final[item_id - 1] for item_id in item_mapping.values()}
