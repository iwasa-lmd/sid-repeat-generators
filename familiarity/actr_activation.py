import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
logger = logging.getLogger(__name__)
ALPHA_DEFAULT = 0.5
LOG_ZERO = -np.inf

def bll_single(timestamps: List[float], t_ref: float, alpha: float=ALPHA_DEFAULT) -> float:
    total = 0.0
    for ts in timestamps:
        if ts >= t_ref:
            break
        dt = t_ref - ts
        if dt <= 0:
            continue
        total += dt ** (-alpha)
    if total == 0.0:
        return LOG_ZERO
    return float(np.log(total))

def bll_batch(track_timestamps: Dict[str, List[float]], t_ref: float, alpha: float=ALPHA_DEFAULT) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for tid, tss in track_timestamps.items():
        val = bll_single(tss, t_ref, alpha)
        if val != LOG_ZERO:
            result[tid] = val
    return result

def compute_item_familiarity_matrix(user_track_timestamps: Dict[int, Dict[str, List[float]]], t_ref: float, alpha: float=ALPHA_DEFAULT, min_listens: int=1) -> Dict[int, Dict[str, float]]:
    fam: Dict[int, Dict[str, float]] = {}
    for uid, tracks in user_track_timestamps.items():
        user_fam: Dict[str, float] = {}
        for tid, tss in tracks.items():
            prior = [t for t in tss if t < t_ref]
            if len(prior) < min_listens:
                continue
            val = bll_single(prior, t_ref, alpha)
            if val != LOG_ZERO:
                user_fam[tid] = val
        if user_fam:
            fam[uid] = user_fam
    return fam

def compute_item_familiarity_at_events(user_track_timestamps: Dict[int, Dict[str, List[float]]], events: List[Tuple[int, str, float]], alpha: float=ALPHA_DEFAULT) -> List[Tuple[int, str, float, float]]:
    result = []
    for uid, tid, t_event in events:
        tss = user_track_timestamps.get(uid, {}).get(tid, [])
        fam = bll_single(tss, t_ref=t_event, alpha=alpha)
        result.append((uid, tid, t_event, fam))
    return result
