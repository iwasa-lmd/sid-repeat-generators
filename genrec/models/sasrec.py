import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

class SASRec(nn.Module):

    def __init__(self, num_items: int, max_seq_len: int=50, embed_dim: int=64, num_heads: int=2, num_blocks: int=2, ffn_dim: int=256, dropout: float=0.2, loss_type: str='bce'):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.loss_type = loss_type
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(embed_dim, eps=1e-08)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        mask = (input_ids != 0).unsqueeze(-1).float()
        x = self.item_embedding(input_ids)
        if self.loss_type != 'bce':
            x = x * self.embed_dim ** 0.5
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = x + self.position_embedding(positions)
        x = self.emb_dropout(x)
        x = x * mask
        for block in self.blocks:
            x = block(x, mask)
            x = x * mask
        x = self.final_norm(x)
        return x

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor]=None, negatives: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden = self._encode(input_ids)
        loss = None
        if targets is not None:
            if self.loss_type == 'bce':
                assert negatives is not None, 'negatives required for BCE loss'
                pos_emb = self.item_embedding(targets)
                neg_emb = self.item_embedding(negatives)
                pos_logits = (hidden * pos_emb).sum(dim=-1)
                neg_logits = (hidden * neg_emb).sum(dim=-1)
                valid_mask = (targets != 0).float()
                pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits), reduction='none')
                neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits), reduction='none')
                loss = ((pos_loss + neg_loss) * valid_mask).sum() / valid_mask.sum()
            else:
                import torch.utils.checkpoint as _ckpt
                valid_mask = targets != 0
                valid_h = hidden[valid_mask]
                valid_t = targets[valid_mask]
                n_valid = valid_h.size(0)
                W = self.item_embedding.weight

                def _chunk_ce(h_c, t_c, W_c):
                    return F.cross_entropy(h_c @ W_c.T, t_c, reduction='sum')
                CHUNK = 256
                loss = hidden.new_zeros(())
                for i in range(0, n_valid, CHUNK):
                    loss = loss + _ckpt.checkpoint(_chunk_ce, valid_h[i:i + CHUNK], valid_t[i:i + CHUNK], W, use_reentrant=False)
                loss = loss / max(n_valid, 1)
        if targets is not None:
            return (None, loss)
        logits = hidden @ self.item_embedding.weight.T
        return (logits, loss)

    def predict_last_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self._encode(input_ids)
        last_hidden = hidden[:, -1, :]
        return last_hidden @ self.item_embedding.weight.T

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, top_k: int=10) -> torch.Tensor:
        last_logits = self.predict_last_logits(input_ids)
        last_logits[:, 0] = float('-inf')
        _, top_k_items = torch.topk(last_logits, top_k, dim=-1)
        return top_k_items

class SASRecBlock(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ffn = PointWiseFeedForward(embed_dim, ffn_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-08)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-08)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.attention(self.norm1(x), x, mask)
        x = self.ffn(self.norm2(x), x)
        return x

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = query.shape
        Q = self.q_proj(query)
        K = self.k_proj(key_value)
        V = self.v_proj(key_value)
        Q = Q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1) * self.scale
        key_mask = mask.squeeze(-1).unsqueeze(1).unsqueeze(2)
        padding_value = -1000000000.0
        scores = scores.masked_fill(key_mask == 0, padding_value)
        causal_mask = torch.triu(torch.ones(L, L, device=scores.device), diagonal=1).bool()
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), padding_value)
        attn_weights = F.softmax(scores, dim=-1)
        query_mask = mask.squeeze(-1).unsqueeze(1).unsqueeze(-1)
        attn_weights = attn_weights * query_mask
        attn_weights = self.dropout(attn_weights)
        out = attn_weights @ V
        out = out.transpose(1, 2).contiguous().view(B, L, self.embed_dim)
        out = out + query
        return out

class PointWiseFeedForward(nn.Module):

    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        out = self.fc2(self.dropout(F.relu(self.fc1(x))))
        out = self.dropout(out)
        return out + residual
