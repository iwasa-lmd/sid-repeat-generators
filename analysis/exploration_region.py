import logging
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from familiarity.actr_activation import bll_single, LOG_ZERO
from familiarity.region_familiarity import build_region_membership
logger = logging.getLogger(__name__)

def compute_first_listen_region_familiarity(first_listen_events: List[Tuple[int, str, float]], sid_index: Dict[str, List[int]], user_track_timestamps: Dict[int, Dict[str, List[float]]], granularity: int, alpha: float=0.5) -> pd.DataFrame:
    region_membership = build_region_membership(sid_index, granularity)
    track_to_region: Dict[str, Tuple[int, ...]] = {}
    for prefix, tids in region_membership.items():
        for tid in tids:
            track_to_region[tid] = prefix
    rows = []
    for uid, tid, t_event in first_listen_events:
        prefix = track_to_region.get(tid)
        if prefix is None:
            continue
        region_tids = region_membership.get(prefix, [])
        user_ts = user_track_timestamps.get(uid, {})
        region_prior_ts: List[float] = []
        for rtid in region_tids:
            if rtid == tid:
                continue
            prior = [t for t in user_ts.get(rtid, []) if t < t_event]
            region_prior_ts.extend(prior)
        if region_prior_ts:
            fam = bll_single(sorted(region_prior_ts), t_event, alpha)
            has_prior = fam != LOG_ZERO
        else:
            fam = LOG_ZERO
            has_prior = False
        rows.append({'user_id': uid, 'track_id': tid, 'timestamp': t_event, 'region_prefix': str(prefix), 'region_fam': fam, 'has_prior_fam': has_prior})
    return pd.DataFrame(rows)

def compute_percentile_ranks(df: pd.DataFrame) -> pd.DataFrame:
    rows_with_fam = df[df['has_prior_fam']].copy()
    if rows_with_fam.empty:
        logger.warning('No first-listen events with prior region familiarity found.')
        return rows_with_fam

    def _rank_within_user(grp: pd.DataFrame) -> pd.DataFrame:
        fam_vals = grp['region_fam'].values
        pct = stats.rankdata(fam_vals) / len(fam_vals)
        grp = grp.copy()
        grp['fam_percentile'] = pct
        return grp
    ranked = rows_with_fam.groupby('user_id', group_keys=False).apply(_rank_within_user)
    return ranked

def ks_test_vs_uniform(percentiles: np.ndarray) -> Dict:
    stat, p_val = stats.kstest(percentiles, 'uniform')
    return {'ks_statistic': float(stat), 'p_value': float(p_val), 'n_events': len(percentiles)}

def kl_divergence_from_uniform(percentiles: np.ndarray, n_bins: int=20) -> float:
    counts, _ = np.histogram(percentiles, bins=n_bins, range=(0, 1))
    q = np.full(n_bins, 1.0 / n_bins)
    p = counts / counts.sum()
    p = np.where(p == 0, 1e-10, p)
    return float(np.sum(p * np.log(p / q)))

def plot_exploration_histogram(percentiles: np.ndarray, output_path: str, title: str='Region familiarity at first-listen (exploration)', n_bins: int=20) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(percentiles, bins=n_bins, range=(0, 1), density=True, alpha=0.7, color='steelblue', label='Observed')
    ax.axhline(1.0, color='red', linestyle='--', label='Uniform baseline')
    ax.set_xlabel('Region familiarity percentile at time of first listen')
    ax.set_ylabel('Density')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f'Saved exploration histogram to {output_path}')

def run_exploration_analysis(first_listen_events: List[Tuple[int, str, float]], sid_index: Dict[str, List[int]], user_track_timestamps: Dict[int, Dict[str, List[float]]], granularity: int, output_dir: str='results', sid_label: str='content', alpha: float=0.5) -> Dict:
    import os
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f'Computing first-listen region familiarity (granularity={granularity})')
    df = compute_first_listen_region_familiarity(first_listen_events, sid_index, user_track_timestamps, granularity, alpha)
    logger.info(f"First-listen events: {len(df)} total, {df['has_prior_fam'].sum()} with prior region familiarity")
    ranked = compute_percentile_ranks(df)
    if ranked.empty:
        return {'error': 'no events with prior familiarity'}
    percentiles = ranked['fam_percentile'].values
    ks = ks_test_vs_uniform(percentiles)
    kl = kl_divergence_from_uniform(percentiles)
    hist_path = os.path.join(output_dir, f'exploration_hist_{sid_label}_gran{granularity}.png')
    plot_exploration_histogram(percentiles, hist_path, title=f'[{sid_label}] Region familiarity at exploration (gran={granularity})')
    result = {'ks_test': ks, 'kl_divergence': kl, 'mean_percentile': float(percentiles.mean()), 'n_events_with_fam': int(df['has_prior_fam'].sum()), 'n_events_without_fam': int((~df['has_prior_fam']).sum()), 'granularity': granularity, 'sid_label': sid_label}
    logger.info(f"RQ-P2 [{sid_label}] KS p={ks['p_value']:.4f}, KL={kl:.4f}, mean_pct={result['mean_percentile']:.3f}")
    return result
