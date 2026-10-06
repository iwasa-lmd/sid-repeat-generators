from typing import NamedTuple, List
from torch import Tensor
FUT_SUFFIX = '_fut'

class SeqData(NamedTuple):
    user_id: int
    item_ids: List[int]
    target_ids: List[int]

class DigerSeqData(NamedTuple):
    user_id: str
    history_track_ids: List[str]
    target_track_ids: List[str]
    is_repeat_flags: List[bool]

class SeqBatch(NamedTuple):
    user_ids: Tensor
    ids: Tensor
    ids_fut: Tensor
    x: Tensor
    x_fut: Tensor
    seq_mask: Tensor

class TokenizedSeqBatch(NamedTuple):
    user_ids: Tensor
    sem_ids: Tensor
    sem_ids_fut: Tensor
    seq_mask: Tensor
    token_type_ids: Tensor
    token_type_ids_fut: Tensor
