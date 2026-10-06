import json
import logging
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from familiarity.actr_activation import bll_single, LOG_ZERO
logger = logging.getLogger(__name__)
GRANULARITY_LEVELS = {'c1': 1, 'c1c2': 2, 'c1c2c3': 3, 'c1c2c3c4': 4}

def load_sid_index(path: str) -> Dict[str, List[int]]:
    with open(path) as f:
        sid = json.load(f)
    return {k: list(v) for k, v in sid.items()}

def build_region_membership(sid_index: Dict[str, List[int]], granularity: int) -> Dict[Tuple[int, ...], List[str]]:
    regions: Dict[Tuple[int, ...], List[str]] = defaultdict(list)
    for tid, codes in sid_index.items():
        prefix = tuple(codes[:granularity])
        regions[prefix].append(tid)
    return dict(regions)

def build_all_region_memberships(sid_index: Dict[str, List[int]]) -> Dict[str, Dict[Tuple[int, ...], List[str]]]:
    return {name: build_region_membership(sid_index, depth) for name, depth in GRANULARITY_LEVELS.items()}

def compute_region_familiarity_from_timestamps(sid_index: Dict[str, List[int]], user_track_timestamps: Dict[int, Dict[str, List[float]]], t_ref: float, granularity: int, alpha: float=0.5) -> Dict[int, Dict[Tuple[int, ...], float]]:
    regions = build_region_membership(sid_index, granularity)
    track_to_region: Dict[str, Tuple[int, ...]] = {}
    for prefix, tids in regions.items():
        for tid in tids:
            track_to_region[tid] = prefix
    result: Dict[int, Dict[Tuple[int, ...], float]] = {}
    for uid, track_ts in user_track_timestamps.items():
        region_events: Dict[Tuple[int, ...], List[float]] = defaultdict(list)
        for tid, tss in track_ts.items():
            prefix = track_to_region.get(tid)
            if prefix is None:
                continue
            prior = [t for t in tss if t < t_ref]
            region_events[prefix].extend(prior)
        user_fam: Dict[Tuple[int, ...], float] = {}
        for prefix, all_ts in region_events.items():
            if not all_ts:
                continue
            val = bll_single(sorted(all_ts), t_ref, alpha)
            if val != LOG_ZERO:
                user_fam[prefix] = val
        if user_fam:
            result[uid] = user_fam
    return result

def aggregate_region_familiarity(item_fam: Dict[int, Dict[str, float]], region_membership: Dict[Tuple[int, ...], List[str]], method: str='sum') -> Dict[int, Dict[Tuple[int, ...], float]]:
    track_to_region: Dict[str, Tuple[int, ...]] = {}
    for prefix, tids in region_membership.items():
        for tid in tids:
            track_to_region[tid] = prefix
    result: Dict[int, Dict[Tuple[int, ...], float]] = {}
    for uid, track_fam in item_fam.items():
        region_vals: Dict[Tuple[int, ...], List[float]] = defaultdict(list)
        for tid, fam in track_fam.items():
            prefix = track_to_region.get(tid)
            if prefix is not None:
                region_vals[prefix].append(fam)
        user_region_fam: Dict[Tuple[int, ...], float] = {}
        for prefix, vals in region_vals.items():
            if not vals:
                continue
            arr = np.array(vals)
            if method == 'sum':
                user_region_fam[prefix] = float(np.logaddexp.reduce(arr))
            elif method == 'mean':
                user_region_fam[prefix] = float(np.mean(arr))
            else:
                raise ValueError(f'Unknown aggregation method: {method}')
        if user_region_fam:
            result[uid] = user_region_fam
    return result

def compute_all_granularity_region_fam(sid_index: Dict[str, List[int]], user_track_timestamps: Dict[int, Dict[str, List[float]]], t_ref: float, alpha: float=0.5, cache_dir: str='processed', sid_label: str='content', force: bool=False) -> Dict[str, Dict[int, Dict[Tuple[int, ...], float]]]:
    os.makedirs(cache_dir, exist_ok=True)
    results: Dict[str, Dict[int, Dict[Tuple[int, ...], float]]] = {}
    for name, depth in GRANULARITY_LEVELS.items():
        cache_path = os.path.join(cache_dir, f'region_fam_{sid_label}_{name}.pkl')
        if not force and os.path.exists(cache_path):
            logger.info(f'Loading cached region familiarity: {cache_path}')
            with open(cache_path, 'rb') as f:
                results[name] = pickle.load(f)
        else:
            logger.info(f'Computing region familiarity: {name} (depth={depth})')
            fam = compute_region_familiarity_from_timestamps(sid_index, user_track_timestamps, t_ref, depth, alpha)
            results[name] = fam
            with open(cache_path, 'wb') as f:
                pickle.dump(fam, f)
    return results

def get_track_region_prefix(sid_index: Dict[str, List[int]], track_id: str, granularity: int) -> Optional[Tuple[int, ...]]:
    codes = sid_index.get(track_id)
    if codes is None:
        return None
    return tuple(codes[:granularity])
