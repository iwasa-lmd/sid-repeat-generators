import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
logger = logging.getLogger(__name__)

def _one_way_icc(groups: List[np.ndarray]) -> float:
    valid = [g for g in groups if len(g) >= 2]
    if len(valid) < 2:
        return float('nan')
    all_vals = np.concatenate(valid)
    grand_mean = all_vals.mean()
    n = len(all_vals)
    k = len(valid)
    ns = np.array([len(g) for g in valid])
    ss_between = sum((ni * (gi.mean() - grand_mean) ** 2 for ni, gi in zip(ns, valid)))
    ss_within = sum((((gi - gi.mean()) ** 2).sum() for gi in valid))
    df_between = k - 1
    df_within = n - k
    if df_between <= 0 or df_within <= 0:
        return float('nan')
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    n0 = (n - (ns ** 2).sum() / n) / (k - 1)
    if ms_within == 0:
        return 1.0
    icc = (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)
    return float(np.clip(icc, 0.0, 1.0))

def compute_user_icc(item_fam: Dict[str, float], sid_index: Dict[str, List[int]], granularity: int) -> float:
    region_vals: Dict[Tuple, List[float]] = defaultdict(list)
    for tid, fam in item_fam.items():
        codes = sid_index.get(tid)
        if codes is None:
            continue
        prefix = tuple(codes[:granularity])
        region_vals[prefix].append(fam)
    groups = [np.array(v) for v in region_vals.values() if len(v) >= 2]
    return _one_way_icc(groups)

def compute_population_icc(item_fam_all: Dict[int, Dict[str, float]], sid_index: Dict[str, List[int]], granularity: int, min_regions: int=2) -> Tuple[float, float, int]:
    user_iccs = []
    for uid, item_fam in item_fam_all.items():
        val = compute_user_icc(item_fam, sid_index, granularity)
        if not np.isnan(val):
            prefixes = set()
            for tid in item_fam:
                codes = sid_index.get(tid)
                if codes is not None:
                    prefixes.add(tuple(codes[:granularity]))
            if len(prefixes) >= min_regions:
                user_iccs.append(val)
    if not user_iccs:
        return (float('nan'), float('nan'), 0)
    arr = np.array(user_iccs)
    return (float(arr.mean()), float(arr.std()), len(arr))

def _shuffle_sid(sid_index: Dict[str, List[int]], rng: np.random.Generator) -> Dict[str, List[int]]:
    tids = list(sid_index.keys())
    codes = list(sid_index.values())
    rng.shuffle(codes)
    return dict(zip(tids, codes))

def permutation_test_icc(item_fam_all: Dict[int, Dict[str, float]], sid_index: Dict[str, List[int]], granularity: int, n_permutations: int=1000, seed: int=42) -> Dict:
    rng = np.random.default_rng(seed)
    obs_icc, obs_std, n_users = compute_population_icc(item_fam_all, sid_index, granularity)
    logger.info(f'Observed ICC (granularity={granularity}): {obs_icc:.4f} ± {obs_std:.4f} (n={n_users})')
    null_iccs = []
    for i in range(n_permutations):
        shuffled = _shuffle_sid(sid_index, rng)
        icc, _, _ = compute_population_icc(item_fam_all, shuffled, granularity)
        if not np.isnan(icc):
            null_iccs.append(icc)
    null_arr = np.array(null_iccs)
    if null_arr.size == 0:
        null_mean = float('nan')
        null_std = float('nan')
        p_value = float('nan')
    else:
        null_mean = float(null_arr.mean())
        null_std = float(null_arr.std())
        p_value = float((null_arr >= obs_icc).mean()) if not np.isnan(obs_icc) else float('nan')
    logger.info(f'Null ICC: {null_mean:.4f} ± {null_std:.4f}, p={p_value:.4f}')
    return {'observed_icc': obs_icc, 'observed_std': obs_std, 'null_mean': null_mean, 'null_std': null_std, 'p_value': p_value, 'n_users': n_users, 'n_permutations': n_permutations, 'granularity': granularity}

def pairwise_region_correlation(item_fam_all: Dict[int, Dict[str, float]], sid_index: Dict[str, List[int]], granularity: int, n_users_sample: int=200, n_pairs_per_user: int=500, seed: int=42) -> Dict:
    rng = np.random.default_rng(seed)
    uids = list(item_fam_all.keys())
    if len(uids) > n_users_sample:
        uids = rng.choice(uids, size=n_users_sample, replace=False).tolist()
    within_diffs = []
    cross_diffs = []
    for uid in uids:
        item_fam = item_fam_all[uid]
        track_ids = [t for t in item_fam if sid_index.get(t) is not None]
        if len(track_ids) < 4:
            continue
        region_of = {t: tuple(sid_index[t][:granularity]) for t in track_ids}
        fam_arr = np.array([item_fam[t] for t in track_ids])
        for _ in range(n_pairs_per_user):
            i, j = rng.integers(0, len(track_ids), size=2)
            if i == j:
                continue
            diff = abs(fam_arr[i] - fam_arr[j])
            if region_of[track_ids[i]] == region_of[track_ids[j]]:
                within_diffs.append(diff)
            else:
                cross_diffs.append(diff)
    if not within_diffs or not cross_diffs:
        return {'within_mean': float('nan'), 'cross_mean': float('nan')}
    w = np.array(within_diffs)
    c = np.array(cross_diffs)
    t_stat, p_val = stats.ttest_ind(w, c, equal_var=False)
    return {'within_mean': float(w.mean()), 'cross_mean': float(c.mean()), 'within_std': float(w.std()), 'cross_std': float(c.std()), 't_stat': float(t_stat), 'p_value': float(p_val), 'n_within_pairs': len(w), 'n_cross_pairs': len(c), 'granularity': granularity}

def icc_summary_table(results: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for sid_type, res in results.items():
        rows.append({'SID type': sid_type, 'ICC (observed)': f"{res['observed_icc']:.3f} ± {res['observed_std']:.3f}", 'Null mean': f"{res['null_mean']:.3f}", 'p-value': f"{res['p_value']:.4f}", 'n users': res['n_users']})
    return pd.DataFrame(rows)
