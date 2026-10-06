import bisect
import json
import logging
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
from genrec.data.music4all_tiger import Music4AllTIGERDataset
DATASET_CONFIG = {'sid_type': 'content', 'l_history': 20, 'k_target': 10, 'min_sessions': 50, 'n_test_sessions': 10, 'n_valid_sessions': 5, 'train_step': 5}
N_RANDOM_PER_SAMPLE = 10
RANDOM_SEED = 42
CACHE_DIR = ROOT / 'results' / 'analysis' / 'cache'

def load_test_dataset(processed_dir: str='processed', fast: bool=False, cfg: Optional[dict]=None) -> Music4AllTIGERDataset:
    cfg = cfg or DATASET_CONFIG
    return Music4AllTIGERDataset(root=processed_dir, train_test_split='test', fast=fast, **cfg)

def build_user_index(test_ds: Music4AllTIGERDataset) -> Dict[int, dict]:
    sid_index = test_ds.sid_index
    n_test = test_ds.n_test_sessions
    user_index: Dict[int, dict] = {}
    for uid in test_ds._user_ids:
        sessions = test_ds._user_sessions[uid]
        n = len(sessions)
        first_seen_c1: Dict[int, int] = {}
        first_seen_c1c2: Dict[Tuple[int, int], int] = {}
        first_seen_c1c3: Dict[Tuple[int, int, int], int] = {}
        first_seen_full: Dict[Tuple[int, int, int, int], int] = {}
        track_occurrences: Dict[str, List[int]] = {}
        for i, sess in enumerate(sessions):
            for tid in sess['track_ids']:
                sid = sid_index.get(tid)
                if sid is None:
                    continue
                c1, c2, c3, c4 = (int(sid[0]), int(sid[1]), int(sid[2]), int(sid[3]))
                if c1 not in first_seen_c1:
                    first_seen_c1[c1] = i
                if (c1, c2) not in first_seen_c1c2:
                    first_seen_c1c2[c1, c2] = i
                if (c1, c2, c3) not in first_seen_c1c3:
                    first_seen_c1c3[c1, c2, c3] = i
                if (c1, c2, c3, c4) not in first_seen_full:
                    first_seen_full[c1, c2, c3, c4] = i
                track_occurrences.setdefault(tid, []).append(i)
        user_index[uid] = {'first_seen_c1': first_seen_c1, 'first_seen_c1c2': first_seen_c1c2, 'first_seen_c1c3': first_seen_c1c3, 'first_seen_full': first_seen_full, 'track_occurrences': track_occurrences, 'n_sessions': n, 'boundary_idx': n - n_test}
    logger.info(f'user_index built for {len(user_index)} users')
    return user_index

def last_seen_before(occurrences: List[int], target_idx: int) -> Optional[int]:
    pos = bisect.bisect_left(occurrences, target_idx)
    if pos == 0:
        return None
    return occurrences[pos - 1]

def _parse_sample_id(user_id_str: str) -> Tuple[int, int]:
    parts = str(user_id_str).split('@')
    return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)

def build_p3(test_ds: Music4AllTIGERDataset, user_index: Dict[int, dict], n_random: int=N_RANDOM_PER_SAMPLE, seed: int=RANDOM_SEED) -> pd.DataFrame:
    from analysis.lib.depth import compute_depth
    sid_index = test_ds.sid_index
    track_id_list = test_ds.track_id_list
    rng = np.random.default_rng(seed)
    n_catalog = len(track_id_list)
    rows = []
    for s in test_ds.samples:
        uid, sess_i = _parse_sample_id(s['user_id'])
        idx = user_index.get(uid)
        if idx is None:
            continue
        n = idx['n_sessions']
        target_idx = n - test_ds.n_test_sessions + sess_i
        args = (idx['first_seen_c1'], idx['first_seen_c1c2'], idx['first_seen_c1c3'], idx['first_seen_full'])
        for tid, sid, is_repeat in zip(s['target_track_ids'], s['target_sids'], s['is_repeat_flags']):
            depth = compute_depth(sid, target_idx, *args)
            recency_gap = None
            if is_repeat:
                occ = idx['track_occurrences'].get(tid, [])
                last = last_seen_before(occ, target_idx)
                if last is not None:
                    recency_gap = target_idx - last
            rows.append({'user_id': uid, 'sample_id': s['user_id'], 'sess_i': sess_i, 'target_idx': target_idx, 'track_id': tid, 'c1': int(sid[0]), 'is_repeat': bool(is_repeat), 'depth': depth, 'recency_gap': recency_gap, 'source': 'target'})
        rand_pos = rng.integers(0, n_catalog, size=n_random)
        for pos in rand_pos:
            r_tid = track_id_list[pos]
            r_sid = sid_index[r_tid]
            depth = compute_depth(r_sid, target_idx, *args)
            rows.append({'user_id': uid, 'sample_id': s['user_id'], 'sess_i': sess_i, 'target_idx': target_idx, 'track_id': r_tid, 'c1': int(r_sid[0]), 'is_repeat': None, 'depth': depth, 'recency_gap': None, 'source': 'random'})
    df = pd.DataFrame(rows)
    logger.info(f'P3 target_depth_table: {len(df)} rows')
    return df

def build_p4(test_ds: Music4AllTIGERDataset, user_index: Dict[int, dict], p3_df: pd.DataFrame) -> pd.DataFrame:
    sid_index = test_ds.sid_index
    target_df = p3_df[p3_df['source'] == 'target']
    by_user = target_df.groupby('user_id')
    rows = []
    for uid in test_ds._user_ids:
        idx = user_index.get(uid)
        if idx is None:
            continue
        boundary_idx = idx['boundary_idx']
        if boundary_idx <= 0:
            continue
        sessions = test_ds._user_sessions[uid][:boundary_idx]
        c1_counts: Counter = Counter()
        unique_tracks = set()
        for sess in sessions:
            for tid in sess['track_ids']:
                sid = sid_index.get(tid)
                if sid is None:
                    continue
                unique_tracks.add(tid)
                c1_counts[int(sid[0])] += 1
        total_plays = sum(c1_counts.values())
        if total_plays == 0:
            continue
        fracs = np.array(sorted(c1_counts.values(), reverse=True)) / total_plays
        entropy = float(-np.sum(fracs * np.log2(fracs)))
        if uid in by_user.groups:
            u_rows = by_user.get_group(uid)
            personal_rep_ratio = float(u_rows['is_repeat'].mean())
            explore_rows = u_rows[u_rows['is_repeat'] == False]
            mean_explore_depth = float(explore_rows['depth'].mean()) if len(explore_rows) else float('nan')
        else:
            personal_rep_ratio = float('nan')
            mean_explore_depth = float('nan')
        rows.append({'user_id': uid, 'history_len_sessions': boundary_idx, 'history_len_tracks': len(unique_tracks), 'n_unique_c1': len(c1_counts), 'c1_entropy': entropy, 'c1_top1_coverage': float(fracs[0]) if len(fracs) >= 1 else 0.0, 'c1_top3_coverage': float(fracs[:3].sum()) if len(fracs) else 0.0, 'c1_top5_coverage': float(fracs[:5].sum()) if len(fracs) else 0.0, 'personal_rep_ratio_truth': personal_rep_ratio, 'mean_explore_depth': mean_explore_depth})
    df = pd.DataFrame(rows)
    logger.info(f'P4 user_profile_table: {len(df)} rows')
    return df

def compute_track_playcounts(processed_dir: str='processed') -> Dict[str, int]:
    dir_slug = str(Path(processed_dir).resolve()).replace('/', '_').strip('_')
    cache_path = CACHE_DIR / f'track_playcounts__{dir_slug}.pkl'
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    sessions_path = Path(processed_dir) / 'user_sessions.pkl'
    with open(sessions_path, 'rb') as f:
        user_sessions = pickle.load(f)
    counts: Counter = Counter()
    for sessions in user_sessions.values():
        for sess in sessions:
            counts.update(sess['track_ids'])
    counts = dict(counts)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(counts, f)
    logger.info(f'track_playcounts computed for {len(counts)} tracks')
    return counts

def run_precompute(processed_dir: str='processed', fast: bool=False, force: bool=False) -> Tuple[Music4AllTIGERDataset, Dict[int, dict], pd.DataFrame, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = '_fast' if fast else ''
    user_index_path = CACHE_DIR / f'user_index{suffix}.pkl'
    p3_path = CACHE_DIR / f'p3_target_depth{suffix}.parquet'
    p4_path = CACHE_DIR / f'p4_user_profile{suffix}.parquet'
    test_ds = load_test_dataset(processed_dir, fast=fast)
    if not force and user_index_path.exists() and p3_path.exists() and p4_path.exists():
        logger.info('Loading precompute cache...')
        with open(user_index_path, 'rb') as f:
            user_index = pickle.load(f)
        p3_df = pd.read_parquet(p3_path)
        p4_df = pd.read_parquet(p4_path)
        return (test_ds, user_index, p3_df, p4_df)
    logger.info('Building user_index (P1/P2)...')
    user_index = build_user_index(test_ds)
    with open(user_index_path, 'wb') as f:
        pickle.dump(user_index, f)
    logger.info('Building P3 target_depth_table...')
    p3_df = build_p3(test_ds, user_index)
    p3_df.to_parquet(p3_path)
    logger.info('Building P4 user_profile_table...')
    p4_df = build_p4(test_ds, user_index, p3_df)
    p4_df.to_parquet(p4_path)
    return (test_ds, user_index, p3_df, p4_df)
