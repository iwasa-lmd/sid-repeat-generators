from typing import Any, Dict, NamedTuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from genrec.models.tiger import Tiger

class TigerNAROutput(NamedTuple):
    loss: Optional[torch.Tensor]
    logits: torch.Tensor

class TigerNAR(nn.Module):

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.tiger = Tiger(config)
        self.d_model = config.get('d_model', 128)
        self.codebook_size = config.get('codebook_size', 256)
        self.sem_id_dim = config.get('sem_id_dim', 4)
        self.heads = nn.ModuleList([nn.Linear(self.d_model, self.codebook_size) for _ in range(self.sem_id_dim)])

    @property
    def num_parameters(self):
        enc_params = sum((p.numel() for p in self.tiger.model.encoder.parameters() if p.requires_grad))
        head_params = sum((p.numel() for p in self.heads.parameters() if p.requires_grad))
        emb_params = sum((p.numel() for p in self.tiger.model.get_input_embeddings().parameters() if p.requires_grad))
        return (enc_params + head_params, emb_params)

    def _pool(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        enc_out = self.tiger.encode(input_ids, attention_mask=attention_mask)
        hidden = enc_out[0]
        if attention_mask is None:
            return hidden.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1.0)
        return summed / count

    def _head_logits(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]):
        pooled = self._pool(input_ids, attention_mask)
        return [head(pooled) for head in self.heads]

    def forward(self, input_ids, attention_mask=None, raw_targets=None):
        head_logits = self._head_logits(input_ids, attention_mask)
        logits = torch.stack(head_logits, dim=1)
        loss = None
        if raw_targets is not None:
            losses = [F.cross_entropy(head_logits[i], raw_targets[:, i]) for i in range(self.sem_id_dim)]
            loss = torch.stack(losses).sum()
        return TigerNAROutput(loss=loss, logits=logits)

    @torch.no_grad()
    def predict_topk(self, input_ids, attention_mask=None, k: int=10, per_head_topb: int=10):
        head_logits = self._head_logits(input_ids, attention_mask)
        B = input_ids.size(0)
        device = input_ids.device
        log_probs = [F.log_softmax(h, dim=-1) for h in head_logits]
        topb_vals, topb_idx = zip(*[lp.topk(per_head_topb, dim=-1) for lp in log_probs])
        combo_scores = topb_vals[0]
        combo_codes = topb_idx[0].unsqueeze(-1)
        for i in range(1, self.sem_id_dim):
            new_scores = combo_scores.unsqueeze(-1) + topb_vals[i].unsqueeze(1)
            N = combo_scores.size(1)
            Bi = topb_vals[i].size(1)
            new_scores = new_scores.view(B, N * Bi)
            prev_codes = combo_codes.unsqueeze(2).expand(-1, -1, Bi, -1)
            new_codes = topb_idx[i].unsqueeze(1).unsqueeze(-1).expand(-1, N, -1, -1)
            combo_codes = torch.cat([prev_codes, new_codes], dim=-1).view(B, N * Bi, i + 1)
            combo_scores = new_scores
        topk_scores, topk_pos = combo_scores.topk(min(k, combo_scores.size(1)), dim=-1)
        topk_codes = torch.gather(combo_codes, 1, topk_pos.unsqueeze(-1).expand(-1, -1, self.sem_id_dim))
        return (topk_codes, topk_scores)
