import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from genrec.models.sasrec import SASRecBlock

class FDSA(nn.Module):

    def __init__(self, num_items: int, max_seq_len: int=200, embed_dim: int=128, num_heads: int=2, num_blocks: int=2, ffn_dim: int=512, dropout: float=0.2, feat_dim: int=512, item_features: Optional[torch.Tensor]=None, loss_type: str='ce'):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.loss_type = loss_type
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        if item_features is None:
            item_features = torch.zeros(num_items + 1, feat_dim)
        assert item_features.shape == (num_items + 1, feat_dim), f'item_features shape {tuple(item_features.shape)} != expected {(num_items + 1, feat_dim)}'
        self.register_buffer('item_features', item_features)
        self.feat_proj = nn.Linear(feat_dim, embed_dim)
        self.item_blocks = nn.ModuleList([SASRecBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)])
        self.feature_blocks = nn.ModuleList([SASRecBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)])
        self.item_norm = nn.LayerNorm(embed_dim, eps=1e-08)
        self.feature_norm = nn.LayerNorm(embed_dim, eps=1e-08)
        self.concat_layer = nn.Linear(embed_dim * 2, embed_dim)
        self.fusion_norm = nn.LayerNorm(embed_dim, eps=1e-08)
        self.fusion_dropout = nn.Dropout(dropout)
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

    def _encode_stream(self, x: torch.Tensor, mask: torch.Tensor, blocks: nn.ModuleList, norm: nn.LayerNorm, positions_emb: torch.Tensor) -> torch.Tensor:
        x = x + positions_emb
        x = self.emb_dropout(x)
        x = x * mask
        for block in blocks:
            x = block(x, mask)
            x = x * mask
        return norm(x)

    def _encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        mask = (input_ids != 0).unsqueeze(-1).float()
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        positions_emb = self.position_embedding(positions)
        item_x = self.item_embedding(input_ids)
        item_out = self._encode_stream(item_x, mask, self.item_blocks, self.item_norm, positions_emb)
        feat_x = self.feat_proj(F.embedding(input_ids, self.item_features))
        feature_out = self._encode_stream(feat_x, mask, self.feature_blocks, self.feature_norm, positions_emb)
        fused = torch.cat([item_out, feature_out], dim=-1)
        fused = self.concat_layer(fused)
        fused = self.fusion_norm(fused)
        fused = self.fusion_dropout(fused)
        return fused

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor]=None, negatives: Optional[torch.Tensor]=None) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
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
                loss = ((pos_loss + neg_loss) * valid_mask).sum() / valid_mask.sum().clamp_min(1)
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
