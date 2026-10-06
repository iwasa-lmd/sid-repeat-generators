import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

class BERT4Rec(nn.Module):
    MASK_TOKEN_OFFSET = 1

    def __init__(self, num_items: int, max_seq_len: int=200, embed_dim: int=64, num_heads: int=2, num_blocks: int=2, ffn_dim: int=256, dropout: float=0.2, mask_prob: float=0.15):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.mask_prob = mask_prob
        self.mask_token = num_items + 1
        vocab_size = num_items + 2
        self.item_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.blocks = nn.ModuleList([BERT4RecBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.prediction_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim, eps=1e-12))
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.item_embedding(input_ids) + self.position_embedding(positions)
        x = self.emb_dropout(self.emb_norm(x))
        pad_mask = input_ids == 0
        for block in self.blocks:
            x = block(x, pad_mask)
        return self.out_norm(x)

    def forward(self, input_ids: torch.Tensor, masked_labels: Optional[torch.Tensor]=None, neg_ids: Optional[torch.Tensor]=None, last_only: bool=False, masked_only: bool=False) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        hidden = self._encode(input_ids)
        if last_only:
            pred = self.prediction_head(hidden[:, -1, :])
            logits_last = pred @ self.item_embedding.weight.T + self.output_bias
            loss = None
            if masked_labels is not None:
                last_labels = masked_labels[:, -1]
                loss = F.cross_entropy(logits_last, last_labels, ignore_index=0)
            return (logits_last.unsqueeze(1), loss)
        if masked_only and masked_labels is not None:
            valid = masked_labels != 0
            if not valid.any():
                return (None, hidden.new_zeros(()).requires_grad_(True))
            pred_m = self.prediction_head(hidden[valid])
            labels_m = masked_labels[valid]
            if neg_ids is not None:
                neg_m = neg_ids[valid]
                pos_emb = self.item_embedding(labels_m)
                neg_emb = self.item_embedding(neg_m)
                pos_score = (pred_m * pos_emb).sum(-1)
                neg_score = (pred_m * neg_emb).sum(-1)
                loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score)) + F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
            else:
                logits_m = pred_m @ self.item_embedding.weight.T + self.output_bias
                loss = F.cross_entropy(logits_m, labels_m)
            return (None, loss)
        pred = self.prediction_head(hidden)
        logits = pred @ self.item_embedding.weight.T + self.output_bias
        loss = None
        if masked_labels is not None:
            loss = F.cross_entropy(logits.view(-1, self.num_items + 2), masked_labels.view(-1), ignore_index=0)
        return (logits, loss)

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, top_k: int=10) -> torch.Tensor:
        B, L = input_ids.shape
        masked = torch.zeros_like(input_ids)
        masked[:, :-1] = input_ids[:, 1:]
        masked[:, -1] = self.mask_token
        logits, _ = self.forward(masked)
        last_logits = logits[:, -1, :]
        last_logits[:, 0] = float('-inf')
        last_logits[:, self.mask_token] = float('-inf')
        _, top_k_items = torch.topk(last_logits, top_k, dim=-1)
        return top_k_items

    def get_last_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        masked = torch.zeros_like(input_ids)
        masked[:, :-1] = input_ids[:, 1:]
        masked[:, -1] = self.mask_token
        logits, _ = self.forward(masked, last_only=True)
        return logits[:, 0, :]

class BERT4RecBlock(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-12)
        self.attn = BidirectionalMHA(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-12)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, embed_dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pad_mask)
        x = x + self.ffn(self.norm2(x))
        return x

class BidirectionalMHA(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.num_heads
        DH = self.head_dim
        qkv = self.qkv(x).reshape(B, L, 3, H, DH).permute(2, 0, 3, 1, 4)
        Q, K, V = (qkv[0], qkv[1], qkv[2])
        scores = Q @ K.transpose(-2, -1) * self.scale
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1000000000.0)
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1, 2).reshape(B, L, D)
        return self.proj(out)

def apply_bert_mask(item_ids: torch.Tensor, mask_token: int, num_items: int, mask_prob: float=0.15) -> Tuple[torch.Tensor, torch.Tensor]:
    masked_ids = item_ids.clone()
    masked_labels = torch.zeros_like(item_ids)
    prob_matrix = torch.full(item_ids.shape, mask_prob, device=item_ids.device)
    prob_matrix[item_ids == 0] = 0.0
    masked_positions = torch.bernoulli(prob_matrix).bool()
    masked_labels[masked_positions] = item_ids[masked_positions]
    masked_ids[masked_positions] = mask_token
    return (masked_ids, masked_labels)
