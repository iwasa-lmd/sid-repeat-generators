import logging
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import torch
logger = logging.getLogger(__name__)
SidTuple = Tuple[int, ...]

def build_global_sid_trie(codebooks: np.ndarray, track_id_list: List[str], sem_id_dim: int=4) -> Tuple[Dict[SidTuple, Set[int]], Dict[SidTuple, List[str]]]:
    prefix_to_next: Dict[SidTuple, Set[int]] = {}
    sid_to_track_ids: Dict[SidTuple, List[str]] = {}
    n_items = codebooks.shape[0]
    for row_idx in range(n_items):
        sid = tuple((int(c) for c in codebooks[row_idx]))
        for depth in range(sem_id_dim):
            prefix = sid[:depth]
            next_code = sid[depth]
            prefix_to_next.setdefault(prefix, set()).add(next_code)
        sid_to_track_ids.setdefault(sid, []).append(track_id_list[row_idx])
    return (prefix_to_next, sid_to_track_ids)

def sid_to_track_id(sid: SidTuple, sid_to_track_ids: Dict[SidTuple, List[str]]) -> Optional[str]:
    matches = sid_to_track_ids.get(sid)
    return matches[0] if matches else None

class ValidSIDTrieLogitProcessor:

    def __init__(self, prefix_to_next: Dict[SidTuple, Set[int]], sid_to_track_ids: Dict[SidTuple, List[str]], batch_history_track_id_sets: Sequence[Set[str]], batch_size: int, num_beams: int, sem_id_dim: int, codebook_size: int):
        self.prefix_to_next = prefix_to_next
        self.sid_to_track_ids = sid_to_track_ids
        self.batch_history_track_id_sets = list(batch_history_track_id_sets)
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.sem_id_dim = sem_id_dim
        self.codebook_size = codebook_size
        self.trie_miss_count = 0
        self.all_history_fallback_count = 0

    def _raw_prefix(self, offsets: List[int]) -> SidTuple:
        raw = []
        for pos, offset_token in enumerate(offsets):
            cb = pos % self.sem_id_dim
            raw.append(int(offset_token) - cb * self.codebook_size - 1)
        return tuple(raw)

    def __call__(self, step: int, logits: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        B = self.batch_size
        K = self.num_beams
        cb_idx = step % self.sem_id_dim
        is_final_step = step == self.sem_id_dim - 1
        n_rows, vocab = logits.shape
        offsets_np = decoder_input_ids[:, 1:step + 1].detach().cpu().tolist()
        allow_mask_np = np.zeros((n_rows, vocab), dtype=bool)
        for b in range(B):
            history_set = self.batch_history_track_id_sets[b] if b < len(self.batch_history_track_id_sets) else set()
            for k in range(K):
                idx = b * K + k
                if idx >= n_rows:
                    break
                raw_prefix = self._raw_prefix(offsets_np[idx])
                allowed = self.prefix_to_next.get(raw_prefix)
                if not allowed:
                    self.trie_miss_count += 1
                    allow_mask_np[idx, :] = True
                    continue
                if is_final_step:
                    non_history_allowed = {code for code in allowed if not self.sid_to_track_ids.get(raw_prefix + (code,)) or not all((t in history_set for t in self.sid_to_track_ids[raw_prefix + (code,)]))}
                    if non_history_allowed:
                        allowed = non_history_allowed
                    else:
                        self.all_history_fallback_count += 1
                for code in allowed:
                    offset = code + cb_idx * self.codebook_size + 1
                    if 0 <= offset < vocab:
                        allow_mask_np[idx, offset] = True
        allow_mask = torch.from_numpy(allow_mask_np).to(logits.device)
        logits = torch.where(allow_mask, logits, torch.full_like(logits, float('-inf')))
        return logits
