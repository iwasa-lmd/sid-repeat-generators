import torch
import gin
from typing import Dict
from typing import List
from typing import NamedTuple
from typing import Optional
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from enum import Enum
from einops import rearrange
from functools import cached_property
from genrec.modules.encoder import MLP
from genrec.modules.loss import CategoricalReconstructionLoss
from genrec.modules.loss import ReconstructionLoss
from genrec.modules.loss import QuantizeLoss
from genrec.modules.normalize import l2norm
from genrec.modules.gumbel import gumbel_softmax_sample
from genrec.modules.gumbel import sample_gumbel
from genrec.modules.kmeans import kmeans_init_
from genrec.modules.normalize import L2Norm

@gin.constants_from_enum
class QuantizeForwardMode(Enum):
    GUMBEL_SOFTMAX = 1
    STE = 2
    ROTATION_TRICK = 3
    SINKHORN = 4
    DIGER = 5

class QuantizeDistance(Enum):
    L2 = 1
    COSINE = 2

class QuantizeOutput(NamedTuple):
    embeddings: Tensor
    ids: Tensor
    loss: Tensor

def efficient_rotation_trick_transform(u, q, e):
    e = rearrange(e, 'b d -> b 1 d')
    w = F.normalize(u + q, p=2, dim=1, eps=1e-06).detach()
    return (e - 2 * (e @ rearrange(w, 'b d -> b d 1') @ rearrange(w, 'b d -> b 1 d')) + 2 * (e @ rearrange(u, 'b d -> b d 1').detach() @ rearrange(q, 'b d -> b 1 d').detach())).squeeze()

@torch.no_grad()
def _sinkhorn_knopp(cost: Tensor, row_marginals: Tensor, col_marginals: Tensor, eps: float=0.05, max_iter: int=50) -> Tensor:
    K = torch.exp(-cost / eps)
    u = torch.ones_like(row_marginals)
    v = torch.ones_like(col_marginals)
    for _ in range(max_iter):
        u = row_marginals / (K @ v + 1e-08)
        v = col_marginals / (K.T @ u + 1e-08)
    P = u.unsqueeze(1) * K * v.unsqueeze(0)
    return P

class Quantize(nn.Module):

    def __init__(self, embed_dim: int, n_embed: int, do_kmeans_init: bool=True, codebook_normalize: bool=False, sim_vq: bool=False, commitment_weight: float=0.25, forward_mode: QuantizeForwardMode=QuantizeForwardMode.GUMBEL_SOFTMAX, distance_mode: QuantizeDistance=QuantizeDistance.L2, use_adaptive_selection: bool=False, hot_threshold_ratio: float=1.5, usage_momentum: float=0.99) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_embed = n_embed
        self.embedding = nn.Embedding(n_embed, embed_dim)
        self.forward_mode = forward_mode
        self.distance_mode = distance_mode
        self.do_kmeans_init = do_kmeans_init
        self.kmeans_initted = False
        self.out_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim, bias=False) if sim_vq else nn.Identity(), L2Norm(dim=-1) if codebook_normalize else nn.Identity())
        self.quantize_loss = QuantizeLoss(commitment_weight)
        self.use_adaptive_selection = use_adaptive_selection
        self.hot_threshold_ratio = hot_threshold_ratio
        self.usage_momentum = usage_momentum
        if use_adaptive_selection:
            self.register_buffer('code_usage_ema', torch.ones(n_embed) / n_embed)
        self._init_weights()

    @property
    def weight(self) -> Tensor:
        return self.embedding.weight

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.uniform_(m.weight)

    @torch.no_grad()
    def _kmeans_init(self, x: Tensor) -> None:
        kmeans_init_(self.embedding.weight, x=x)
        self.kmeans_initted = True

    def get_item_embeddings(self, item_ids) -> Tensor:
        return self.out_proj(self.embedding(item_ids))

    def forward(self, x, temperature, gumbel_noise_scale: float=1.0) -> QuantizeOutput:
        assert x.shape[-1] == self.embed_dim
        if self.do_kmeans_init and (not self.kmeans_initted):
            self._kmeans_init(x=x)
        codebook = self.out_proj(self.embedding.weight)
        if self.distance_mode == QuantizeDistance.L2:
            dist = (x ** 2).sum(axis=1, keepdim=True) + (codebook.T ** 2).sum(axis=0, keepdim=True) - 2 * x @ codebook.T
        elif self.distance_mode == QuantizeDistance.COSINE:
            dist = -(x / x.norm(dim=1, keepdim=True) @ (codebook.T / codebook.T.norm(dim=0, keepdim=True)))
        else:
            raise ValueError(f'Unsupported Quantize distance mode: {self.distance_mode}')
        _, ids = dist.detach().min(axis=1)
        if self.training:
            if self.forward_mode == QuantizeForwardMode.GUMBEL_SOFTMAX:
                weights = gumbel_softmax_sample(-dist, temperature=temperature, device=self.device)
                emb = weights @ codebook
                emb_out = emb
            elif self.forward_mode == QuantizeForwardMode.STE:
                emb = self.get_item_embeddings(ids)
                emb_out = x + (emb - x).detach()
            elif self.forward_mode == QuantizeForwardMode.ROTATION_TRICK:
                emb = self.get_item_embeddings(ids)
                emb_out = efficient_rotation_trick_transform(x / (x.norm(dim=-1, keepdim=True) + 1e-08), emb / (emb.norm(dim=-1, keepdim=True) + 1e-08), x)
            elif self.forward_mode == QuantizeForwardMode.SINKHORN:
                B, K = dist.shape
                max_d, min_d = (dist.max(), dist.min())
                mid = (max_d + min_d) / 2
                amp = max_d - mid + 1e-05
                dist_norm = ((dist - mid) / amp).double()
                row_marginals = torch.full((B,), 1.0 / B, device=self.device, dtype=dist_norm.dtype)
                col_marginals = torch.full((K,), 1.0 / K, device=self.device, dtype=dist_norm.dtype)
                P = _sinkhorn_knopp(cost=dist_norm, row_marginals=row_marginals, col_marginals=col_marginals, eps=0.003, max_iter=100).detach()
                sk_ids = P.argmax(dim=-1)
                emb = self.get_item_embeddings(sk_ids)
                emb_out = x + (emb - x).detach()
                ids = sk_ids
            elif self.forward_mode == QuantizeForwardMode.DIGER:
                indices_deterministic = ids
                g = sample_gumbel(dist.shape, device=self.device)
                noisy_logits = -dist + gumbel_noise_scale * g
                indices_gumbel = noisy_logits.argmax(dim=-1)
                ind_soft_gumbel = F.softmax(noisy_logits / temperature, dim=-1)
                if self.use_adaptive_selection:
                    with torch.no_grad():
                        counts = torch.bincount(indices_deterministic, minlength=self.n_embed).float()
                        current_freq = counts / counts.sum().clamp(min=1.0)
                        self.code_usage_ema.mul_(self.usage_momentum).add_((1.0 - self.usage_momentum) * current_freq)
                    avg_freq = 1.0 / self.n_embed
                    hot_threshold = self.hot_threshold_ratio * avg_freq
                    assigned_freqs = self.code_usage_ema[indices_deterministic]
                    is_hot = assigned_freqs > hot_threshold
                    ind_soft_det = F.softmax(-dist / temperature, dim=-1)
                    indices_selected = torch.where(is_hot, indices_gumbel, indices_deterministic)
                    ind_soft = torch.where(is_hot.unsqueeze(-1), ind_soft_gumbel, ind_soft_det)
                else:
                    indices_selected = indices_gumbel
                    ind_soft = ind_soft_gumbel
                ind_hard = F.one_hot(indices_selected, self.n_embed).to(codebook.dtype)
                ind = ind_hard - ind_soft.detach() + ind_soft
                emb_out = torch.matmul(ind, codebook)
                ids = indices_selected
                emb = emb_out
            else:
                raise ValueError(f'Unsupported Quantize forward mode: {self.forward_mode}')
            loss = self.quantize_loss(query=x, value=emb)
        else:
            emb_out = self.get_item_embeddings(ids)
            loss = self.quantize_loss(query=x, value=emb_out)
        return QuantizeOutput(embeddings=emb_out, ids=ids, loss=loss)

class RqVaeOutput(NamedTuple):
    embeddings: Tensor
    residuals: Tensor
    sem_ids: Tensor
    quantize_loss: Tensor

class RqVaeComputedLosses(NamedTuple):
    loss: Tensor
    reconstruction_loss: Tensor
    rqvae_loss: Tensor
    embs_norm: Tensor
    p_unique_ids: Tensor

class RqVae(nn.Module):

    def __init__(self, input_dim: int, embed_dim: int, hidden_dims: List[int], codebook_size: int, codebook_kmeans_init: bool=True, codebook_normalize: bool=False, codebook_sim_vq: bool=False, codebook_mode: QuantizeForwardMode=QuantizeForwardMode.GUMBEL_SOFTMAX, codebook_last_layer_mode: QuantizeForwardMode=QuantizeForwardMode.GUMBEL_SOFTMAX, n_layers: int=3, commitment_weight: float=0.25, n_cat_features: int=18, use_adaptive_selection: bool=False, hot_threshold_ratio: float=1.5, usage_momentum: float=0.99) -> None:
        self._config = locals()
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight
        self.n_cat_feats = n_cat_features
        self.layers = []
        for i in range(n_layers):
            mode = codebook_mode if i < n_layers - 1 else codebook_last_layer_mode
            self.layers.append(Quantize(embed_dim=embed_dim, n_embed=codebook_size, forward_mode=mode, do_kmeans_init=codebook_kmeans_init, codebook_normalize=i == 0 and codebook_normalize, sim_vq=codebook_sim_vq, commitment_weight=commitment_weight, distance_mode=QuantizeDistance.L2, use_adaptive_selection=use_adaptive_selection, hot_threshold_ratio=hot_threshold_ratio, usage_momentum=usage_momentum))
        self.layers = nn.ModuleList(modules=self.layers)
        self.encoder = MLP(input_dim=input_dim, hidden_dims=hidden_dims, out_dim=embed_dim, normalize=codebook_normalize)
        self.decoder = MLP(input_dim=embed_dim, hidden_dims=hidden_dims[-1::-1], out_dim=input_dim, normalize=True)
        self.reconstruction_loss = CategoricalReconstructionLoss(n_cat_features) if n_cat_features != 0 else ReconstructionLoss()

    @cached_property
    def config(self) -> dict:
        return self._config

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def load_pretrained(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(state['model'])
        if 'iter' in state:
            print(f"---Loaded RQVAE Iter {state['iter']}---")
        elif 'epoch' in state:
            print(f"---Loaded RQVAE Epoch {state['epoch']}---")
        else:
            print(f'---Loaded RQVAE from {path}---')

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, x: Tensor) -> Tensor:
        return self.decoder(x)

    def get_semantic_ids(self, x: Tensor, gumbel_t: float=0.001, gumbel_noise_scale: float=1.0) -> RqVaeOutput:
        res = self.encode(x)
        quantize_loss = 0
        embs, residuals, sem_ids = ([], [], [])
        for layer in self.layers:
            residuals.append(res)
            quantized = layer(res, temperature=gumbel_t, gumbel_noise_scale=gumbel_noise_scale)
            quantize_loss = quantize_loss + quantized.loss
            emb, id = (quantized.embeddings, quantized.ids)
            res = res - emb
            sem_ids.append(id)
            embs.append(emb)
        return RqVaeOutput(embeddings=rearrange(embs, 'b h d -> h d b'), residuals=rearrange(residuals, 'b h d -> h d b'), sem_ids=rearrange(sem_ids, 'b d -> d b'), quantize_loss=quantize_loss)

    def compute_losses_from_quantized(self, quantized: RqVaeOutput, x: Tensor) -> RqVaeComputedLosses:
        embs, residuals = (quantized.embeddings, quantized.residuals)
        x_hat = self.decode(embs.sum(axis=-1))
        if self.n_cat_feats > 0:
            x_hat = torch.cat([l2norm(x_hat[..., :-self.n_cat_feats]), x_hat[..., -self.n_cat_feats:]], dim=-1)
        else:
            x_hat = l2norm(x_hat)
        reconstruction_loss = self.reconstruction_loss(x_hat, x)
        rqvae_loss = quantized.quantize_loss
        loss = (reconstruction_loss + rqvae_loss).mean()
        with torch.no_grad():
            embs_norm = embs.norm(dim=1)
            p_unique_ids = (~torch.triu((rearrange(quantized.sem_ids, 'b d -> b 1 d') == rearrange(quantized.sem_ids, 'b d -> 1 b d')).all(axis=-1), diagonal=1)).all(axis=1).sum() / quantized.sem_ids.shape[0]
        return RqVaeComputedLosses(loss=loss, reconstruction_loss=reconstruction_loss.mean(), rqvae_loss=rqvae_loss.mean(), embs_norm=embs_norm, p_unique_ids=p_unique_ids)

    def forward(self, batch: Tensor, gumbel_t: float) -> RqVaeComputedLosses:
        x = batch
        quantized = self.get_semantic_ids(x, gumbel_t)
        return self.compute_losses_from_quantized(quantized, x)
