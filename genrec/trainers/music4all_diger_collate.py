from typing import Dict, List, Tuple
import torch
from genrec.data.schemas import DigerSeqData

def _build_unique_index_and_history(samples_history: List[List[str]], track_to_row: Dict[str, int], max_history_items: int) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    B = len(samples_history)
    unique_tids: List[str] = []
    tid_to_local: Dict[str, int] = {}

    def get_local(tid: str) -> int:
        idx = tid_to_local.get(tid)
        if idx is None:
            idx = len(unique_tids)
            tid_to_local[tid] = idx
            unique_tids.append(tid)
        return idx
    history_idx = torch.zeros(B, max_history_items, dtype=torch.long)
    history_mask = torch.zeros(B, max_history_items, dtype=torch.long)
    for i, hist in enumerate(samples_history):
        hist = hist[-max_history_items:]
        L = len(hist)
        start = max_history_items - L
        for j, tid in enumerate(hist):
            history_idx[i, start + j] = get_local(tid)
        history_mask[i, start:] = 1
    return (unique_tids, history_idx, history_mask)

def diger_train_collate(batch: List[DigerSeqData], track_to_row: Dict[str, int], content_features: torch.Tensor, max_history_items: int) -> Dict[str, torch.Tensor]:
    histories = [s.history_track_ids for s in batch]
    unique_tids, history_idx, history_mask = _build_unique_index_and_history(histories, track_to_row, max_history_items)
    tid_to_local = {tid: i for i, tid in enumerate(unique_tids)}
    target_idx = torch.zeros(len(batch), dtype=torch.long)
    for i, sample in enumerate(batch):
        tid = sample.target_track_ids[0]
        idx = tid_to_local.get(tid)
        if idx is None:
            idx = len(unique_tids)
            tid_to_local[tid] = idx
            unique_tids.append(tid)
        target_idx[i] = idx
    rows = [track_to_row[t] for t in unique_tids]
    unique_content = content_features[rows]
    is_repeat = torch.tensor([s.is_repeat_flags[0] for s in batch], dtype=torch.bool)
    return {'unique_content': unique_content, 'history_idx': history_idx, 'history_mask': history_mask, 'target_idx': target_idx, 'is_repeat': is_repeat}

def diger_eval_collate(batch: List[DigerSeqData], track_to_row: Dict[str, int], content_features: torch.Tensor, max_history_items: int) -> Dict:
    histories = [s.history_track_ids for s in batch]
    unique_tids, history_idx, history_mask = _build_unique_index_and_history(histories, track_to_row, max_history_items)
    rows = [track_to_row[t] for t in unique_tids]
    unique_content = content_features[rows]
    meta = [{'user_id': s.user_id, 'target_track_ids': s.target_track_ids, 'is_repeat_flags': s.is_repeat_flags} for s in batch]
    return {'unique_content': unique_content, 'history_idx': history_idx, 'history_mask': history_mask, 'meta': meta}
