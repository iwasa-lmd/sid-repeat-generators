import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

class HSTU(nn.Module):

    def __init__(self, num_items: int, max_seq_len: int=50, embed_dim: int=64, num_heads: int=2, num_blocks: int=2, dropout: float=0.2, num_position_buckets: int=32, num_time_buckets: int=64, max_position_distance: int=128, use_temporal_bias: bool=True):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.use_temporal_bias = use_temporal_bias
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([HSTULayer(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, num_position_buckets=num_position_buckets, num_time_buckets=num_time_buckets, max_position_distance=max_position_distance, use_temporal_bias=use_temporal_bias) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, timestamps: Optional[torch.Tensor]=None, targets: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L = input_ids.shape
        device = input_ids.device
        causal_mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, causal_mask, padding_mask, timestamps)
        x = self.final_norm(x)
        logits = x @ self.item_embedding.weight.T
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.num_items + 1), targets.view(-1), ignore_index=0)
        return (logits, loss)

    def forward_sampled_softmax(self, input_ids: torch.Tensor, timestamps: Optional[torch.Tensor]=None, targets: Optional[torch.Tensor]=None, num_negatives: int=128, temperature: float=0.05, l2_norm: bool=True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L = input_ids.shape
        device = input_ids.device
        causal_mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, causal_mask, padding_mask, timestamps)
        x = self.final_norm(x)
        logits = x @ self.item_embedding.weight.T
        loss = None
        if targets is not None:
            x_flat = x.view(-1, self.embed_dim)
            targets_flat = targets.view(-1)
            valid_mask = targets_flat != 0
            x_valid = x_flat[valid_mask]
            targets_valid = targets_flat[valid_mask]
            if x_valid.size(0) > 0:
                pos_emb = self.item_embedding(targets_valid)
                neg_ids = torch.randint(1, self.num_items + 1, (num_negatives,), device=device)
                neg_emb = self.item_embedding(neg_ids)
                if l2_norm:
                    x_valid = F.normalize(x_valid, dim=-1)
                    pos_emb = F.normalize(pos_emb, dim=-1)
                    neg_emb = F.normalize(neg_emb, dim=-1)
                pos_logits = (x_valid * pos_emb).sum(dim=-1, keepdim=True)
                neg_logits = x_valid @ neg_emb.T
                all_logits = torch.cat([pos_logits, neg_logits], dim=-1) / temperature
                loss_targets = torch.zeros(x_valid.size(0), device=device, dtype=torch.long)
                loss = F.cross_entropy(all_logits, loss_targets)
        return (logits, loss)

    def predict_last_logits(self, input_ids: torch.Tensor, timestamps: Optional[torch.Tensor]=None) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        causal_mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, causal_mask, padding_mask, timestamps)
        x = self.final_norm(x)
        return x[:, -1, :] @ self.item_embedding.weight.T

    def compute_ce_loss(self, input_ids: torch.Tensor, targets: torch.Tensor, timestamps: Optional[torch.Tensor]=None) -> torch.Tensor:
        import torch.utils.checkpoint as _ckpt
        B, L = input_ids.shape
        device = input_ids.device
        causal_mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, causal_mask, padding_mask, timestamps)
        x = self.final_norm(x)
        valid_mask = targets != 0
        valid_h = x[valid_mask]
        valid_t = targets[valid_mask]
        n_valid = valid_h.size(0)
        if n_valid == 0:
            return x.new_zeros(())
        W = self.item_embedding.weight

        def _chunk_ce(h_c, t_c, W_):
            return F.cross_entropy(h_c @ W_.T, t_c, reduction='sum')
        CHUNK = 256
        loss = x.new_zeros(())
        for i in range(0, n_valid, CHUNK):
            loss = loss + _ckpt.checkpoint(_chunk_ce, valid_h[i:i + CHUNK], valid_t[i:i + CHUNK], W, use_reentrant=False)
        return loss / n_valid

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, timestamps: Optional[torch.Tensor]=None, top_k: int=10) -> torch.Tensor:
        last_logits = self.predict_last_logits(input_ids, timestamps)
        last_logits[:, 0] = float('-inf')
        _, top_k_items = torch.topk(last_logits, top_k, dim=-1)
        return top_k_items

class HSTULayer(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float, num_position_buckets: int, num_time_buckets: int, max_position_distance: int, use_temporal_bias: bool):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_temporal_bias = use_temporal_bias
        assert embed_dim % num_heads == 0
        self.projection = nn.Linear(embed_dim, 4 * embed_dim)
        self.position_bias = RelativePositionBias(num_buckets=num_position_buckets, max_distance=max_position_distance, num_heads=num_heads)
        if use_temporal_bias:
            self.temporal_bias = TemporalBias(num_buckets=num_time_buckets, num_heads=num_heads)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, 4 * embed_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * embed_dim, embed_dim), nn.Dropout(dropout))
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor, padding_mask: torch.Tensor, timestamps: Optional[torch.Tensor]=None) -> torch.Tensor:
        B, L, D = x.shape
        residual = x
        projected = F.silu(self.projection(x))
        U, V, Q, K = projected.chunk(4, dim=-1)
        Q = Q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1)
        pos_bias = self.position_bias(L, x.device)
        scores = scores + pos_bias.unsqueeze(0)
        if self.use_temporal_bias and timestamps is not None:
            time_bias = self.temporal_bias(timestamps)
            scores = scores + time_bias
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1000000000.0)
        scores = scores.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), -1000000000.0)
        attn_weights = F.silu(scores)
        attn_output = attn_weights @ V
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, D)
        attn_output = self.attn_norm(attn_output)
        attn_output = attn_output * U
        x = residual + self.dropout(attn_output)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class RelativePositionBias(nn.Module):

    def __init__(self, num_buckets: int=32, max_distance: int=128, num_heads: int=2):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.num_heads = num_heads
        self.relative_attention_bias = nn.Embedding(num_buckets, num_heads)

    def _relative_position_bucket(self, relative_position: torch.Tensor) -> torch.Tensor:
        num_buckets = self.num_buckets
        max_distance = self.max_distance
        relative_position = torch.clamp(relative_position, min=0)
        max_exact = num_buckets // 2
        is_small = relative_position < max_exact
        relative_position_if_large = max_exact + (torch.log(relative_position.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)).long()
        relative_position_if_large = torch.clamp(relative_position_if_large, max=num_buckets - 1)
        bucket = torch.where(is_small, relative_position, relative_position_if_large)
        return bucket

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device)
        relative_position = positions.unsqueeze(0) - positions.unsqueeze(1)
        buckets = self._relative_position_bucket(relative_position)
        bias = self.relative_attention_bias(buckets)
        bias = bias.permute(2, 0, 1)
        return bias

class TemporalBias(nn.Module):

    def __init__(self, num_buckets: int=64, num_heads: int=2):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.temporal_attention_bias = nn.Embedding(num_buckets, num_heads)

    def _temporal_bucket(self, time_diff: torch.Tensor) -> torch.Tensor:
        abs_diff = torch.clamp(torch.abs(time_diff), min=1).float()
        buckets = (torch.log(abs_diff) / 0.693).long()
        buckets = torch.clamp(buckets, min=0, max=self.num_buckets - 1)
        return buckets

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        B, L = timestamps.shape
        time_diff = timestamps.unsqueeze(2) - timestamps.unsqueeze(1)
        buckets = self._temporal_bucket(time_diff)
        bias = self.temporal_attention_bias(buckets)
        bias = bias.permute(0, 3, 1, 2)
        return bias
