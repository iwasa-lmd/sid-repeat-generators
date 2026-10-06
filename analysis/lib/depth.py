from typing import Dict, Sequence, Tuple
Sid = Tuple[int, int, int, int]

def compute_depth(sid: Sequence[int], target_idx: int, first_seen_c1: Dict[int, int], first_seen_c1c2: Dict[Tuple[int, int], int], first_seen_c1c3: Dict[Tuple[int, int, int], int], first_seen_full: Dict[Sid, int]) -> int:
    c1 = int(sid[0])
    c1c2 = (int(sid[0]), int(sid[1]))
    c1c3 = (int(sid[0]), int(sid[1]), int(sid[2]))
    full = (int(sid[0]), int(sid[1]), int(sid[2]), int(sid[3]))
    seen = first_seen_full.get(full)
    if seen is not None and seen < target_idx:
        return 4
    seen = first_seen_c1c3.get(c1c3)
    if seen is not None and seen < target_idx:
        return 3
    seen = first_seen_c1c2.get(c1c2)
    if seen is not None and seen < target_idx:
        return 2
    seen = first_seen_c1.get(c1)
    if seen is not None and seen < target_idx:
        return 1
    return 0
