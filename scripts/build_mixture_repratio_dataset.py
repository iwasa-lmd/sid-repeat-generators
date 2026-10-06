import argparse
import importlib.util
import json
import logging
import pickle
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
from analysis.lib.precompute import compute_track_playcounts
from familiarity.actr_activation import bll_single
N_TEST_SESSIONS = 10
N_VALID_SESSIONS = 5
N_POP_BUCKETS_GENRE = 10
ACTR_ALPHA_DEFAULT = 0.5
BURN_IN_SESSIONS_DEFAULT = 5
COLLAPSE_CHECK_WINDOW = 100

def load_sweep_module():
    path = Path(__file__).resolve().parent / 'repratio_truth_sweep.py'
    spec = importlib.util.spec_from_file_location('repratio_truth_sweep', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_legacy_dataset_module():
    path = Path(__file__).resolve().parent / 'build_synthetic_repratio_dataset.py'
    spec = importlib.util.spec_from_file_location('build_synthetic_repratio_dataset', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def assert_timestamps_monotonic(user_sessions: dict) -> None:
    bad_users = []
    for uid, sessions in user_sessions.items():
        prev_last = -float('inf')
        for sess in sessions:
            ts = sess['timestamps']
            if ts and ts[0] < prev_last:
                bad_users.append(uid)
                break
            if any((t2 < t1 for t1, t2 in zip(ts, ts[1:]))):
                bad_users.append(uid)
                break
            if ts:
                prev_last = ts[-1]
    if bad_users:
        raise ValueError(f'{len(bad_users)} users have non-monotonic timestamps (e.g. {bad_users[:5]}). Aborting: ACT-R weights require monotonic timestamps.')
    logger.info('assert_timestamps_monotonic: OK')

def build_transition_table(user_sessions: dict) -> Dict[str, Counter]:
    table: Dict[str, Counter] = defaultdict(Counter)
    for sessions in user_sessions.values():
        prev_last: Optional[str] = None
        for sess in sessions:
            tids = sess['track_ids']
            if not tids:
                continue
            if prev_last is not None:
                table[prev_last][tids[0]] += 1
            for a, b in zip(tids, tids[1:]):
                table[a][b] += 1
            prev_last = tids[-1]
    return dict(table)

def build_user_genre_profiles(user_sessions: dict, genre_map: Dict[str, str]) -> Dict[object, Set[str]]:
    profiles: Dict[object, Set[str]] = {}
    for uid, sessions in user_sessions.items():
        genres: Set[str] = set()
        for sess in sessions:
            for tid in sess['track_ids']:
                genres.add(genre_map.get(tid, '__unknown__'))
        profiles[uid] = genres
    return profiles

def compute_historical_weights(synthetic_ts_before_session: Dict[str, List[float]], session_start_time: float, actr_alpha: float=ACTR_ALPHA_DEFAULT) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for tid, ts_list in synthetic_ts_before_session.items():
        val = bll_single(ts_list, t_ref=session_start_time, alpha=actr_alpha)
        if val != float('-inf'):
            weights[tid] = float(np.exp(val))
    return weights
GENRE_BOOST_DEFAULT = 2.5

def sample_repeat_track_actr(historical_weights: Dict[str, float], rng: np.random.Generator, genre_map: Optional[Dict[str, str]]=None, anchor: Optional[str]=None, genre_boost: float=GENRE_BOOST_DEFAULT) -> Optional[str]:
    if not historical_weights:
        return None
    weights_map = dict(historical_weights)
    if genre_map is not None and anchor is not None and (genre_boost != 1.0):
        anchor_genre = genre_map.get(anchor, '__unknown__')
        for t in weights_map:
            if genre_map.get(t, '__unknown__') == anchor_genre:
                weights_map[t] *= genre_boost
    tids = list(weights_map.keys())
    weights = np.array([weights_map[t] for t in tids], dtype=float)
    total = weights.sum()
    if total <= 0:
        return None
    idx = rng.choice(len(tids), p=weights / total)
    return tids[idx]

def make_personalized_explore_sampler(transition_table: Dict[str, Counter], user_genre_profiles: Dict[object, Set[str]], genre_map: Dict[str, str], genre_pop_sampler, genre_boost: float=GENRE_BOOST_DEFAULT):

    def sampler(uid, anchor: Optional[str], history_set_so_far: Set[str], rng: np.random.Generator) -> Optional[str]:
        user_genres = user_genre_profiles.get(uid, set())
        if anchor is not None:
            succ = transition_table.get(anchor)
            if succ:
                candidates = [t for t in succ if t not in history_set_so_far]
                if candidates:
                    weights = np.array([succ[t] * (genre_boost if genre_map.get(t, '__unknown__') in user_genres else 1.0) for t in candidates], dtype=float)
                    idx = rng.choice(len(candidates), p=weights / weights.sum())
                    return candidates[idx]
        exclude = set(history_set_so_far)
        obs_exp: List[str] = []
        if anchor is not None:
            exclude.add(anchor)
            obs_exp = [anchor]
        picked = genre_pop_sampler(obs_exp, history_set_so_far, exclude, 1, rng)
        return picked[0] if picked else None
    return sampler

def build_synthetic_user_sessions_mixture(user_sessions: dict, alpha: float, personalized_sampler, burn_in_sessions: int, rng: np.random.Generator, actr_alpha: float=ACTR_ALPHA_DEFAULT, genre_map: Optional[Dict[str, str]]=None, genre_boost: float=GENRE_BOOST_DEFAULT) -> dict:
    new_user_sessions: dict = {}
    for base_uid, sessions in user_sessions.items():
        synthetic_ts: Dict[str, List[float]] = {}
        history_set_so_far: Set[str] = set()
        anchor: Optional[str] = None
        new_sessions = []
        for sess_idx, sess in enumerate(sessions):
            timestamps = sess['timestamps']
            track_ids = sess['track_ids']
            is_burn_in = sess_idx < burn_in_sessions
            session_start = timestamps[0] if timestamps else 0.0
            historical_weights = {} if is_burn_in else compute_historical_weights(synthetic_ts, session_start, actr_alpha)
            current_session_new: Dict[str, List[float]] = {}
            new_track_ids: List[str] = []
            for i, tid in enumerate(track_ids):
                real_t = timestamps[i] if i < len(timestamps) else session_start
                chosen: Optional[str] = None
                if not is_burn_in and rng.random() < alpha:
                    chosen = sample_repeat_track_actr(historical_weights, rng, genre_map, anchor, genre_boost)
                if chosen is None:
                    chosen = personalized_sampler(base_uid, anchor, history_set_so_far, rng)
                if chosen is None:
                    logger.warning(f'user {base_uid}: exploration candidates exhausted, using the previous track')
                    chosen = anchor if anchor is not None else tid
                new_track_ids.append(chosen)
                current_session_new.setdefault(chosen, []).append(real_t)
                history_set_so_far.add(chosen)
                anchor = chosen
            for tid_out, ts_list in current_session_new.items():
                synthetic_ts.setdefault(tid_out, []).extend(ts_list)
            new_sessions.append({**sess, 'track_ids': new_track_ids})
        new_user_sessions[base_uid] = new_sessions
    return new_user_sessions

def compute_collapse_stats(new_user_sessions: dict, window: int=COLLAPSE_CHECK_WINDOW) -> dict:
    shares = []
    for sessions in new_user_sessions.values():
        all_tracks = [tid for sess in sessions for tid in sess['track_ids']]
        if not all_tracks:
            continue
        recent = all_tracks[-window:] if len(all_tracks) > window else all_tracks
        counts = Counter(recent)
        top_share = counts.most_common(1)[0][1] / len(recent)
        shares.append(top_share)
    if not shares:
        return {'n_users': 0}
    arr = np.array(shares)
    return {'n_users': int(len(arr)), 'mean_max_share': float(arr.mean()), 'p95_max_share': float(np.percentile(arr, 95)), 'max_max_share': float(arr.max())}

def load_yambda_pseudo_genre_map(processed_dir: Path, catalog_track_ids) -> Dict[str, str]:
    genre_path = processed_dir / 'pseudo_genre_map.json'
    with open(genre_path) as f:
        raw = json.load(f)
    catalog_track_ids = set(catalog_track_ids)
    return {tid: genre for tid, genre in raw.items() if tid in catalog_track_ids}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ratio', type=float, required=True)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--sid_types', nargs='+', default=['content'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--check_users', type=int, default=None)
    p.add_argument('--n_test_sessions', type=int, default=N_TEST_SESSIONS)
    p.add_argument('--n_valid_sessions', type=int, default=N_VALID_SESSIONS)
    p.add_argument('--burn_in_sessions', type=int, default=BURN_IN_SESSIONS_DEFAULT)
    p.add_argument('--actr_alpha', type=float, default=ACTR_ALPHA_DEFAULT)
    p.add_argument('--genre_boost', type=float, default=GENRE_BOOST_DEFAULT)
    p.add_argument('--genre_source', choices=['music4all', 'yambda'], default='music4all')
    return p.parse_args()

def main():
    args = parse_args()
    processed_dir = ROOT / args.processed_dir
    out_dir = ROOT / args.out_dir
    logger.info(f"Loading user_sessions from {processed_dir / 'user_sessions.pkl'} ...")
    with open(processed_dir / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    logger.info(f'  {len(user_sessions)} users loaded')
    if args.check_users is not None:
        import itertools
        user_sessions = dict(itertools.islice(user_sessions.items(), args.check_users))
        logger.info(f'  --check_users: subset to {len(user_sessions)} users')
    logger.info('Checking timestamps monotonicity ...')
    assert_timestamps_monotonic(user_sessions)
    logger.info('Computing track playcounts / popularity buckets ...')
    playcounts = compute_track_playcounts(str(processed_dir))
    sweep_mod = load_sweep_module()
    legacy_mod = load_legacy_dataset_module()
    track_bucket, bucket_tracks = sweep_mod.build_popularity_buckets(playcounts)
    logger.info(f'Loading track genre map (genre_source={args.genre_source}) ...')
    if args.genre_source == 'yambda':
        genre_map = load_yambda_pseudo_genre_map(processed_dir, set(playcounts.keys()))
    else:
        genre_map = legacy_mod.load_track_genre_map(ROOT / 'data', set(playcounts.keys()))
    logger.info(f'  {len(genre_map)} / {len(playcounts)} tracks with a genre')
    track_genre_pop, genre_bucket_tracks = legacy_mod.build_genre_pop_buckets(playcounts, genre_map)
    genre_pop_sampler = legacy_mod.make_genre_aware_explore_sampler(track_genre_pop, genre_bucket_tracks, N_POP_BUCKETS_GENRE, track_bucket, bucket_tracks, sweep_mod)
    logger.info('Building transition table (real data, once) ...')
    transition_table = build_transition_table(user_sessions)
    logger.info(f'  {len(transition_table)} anchor tracks with observed successors')
    logger.info('Building per-user genre profiles (real data, once) ...')
    user_genre_profiles = build_user_genre_profiles(user_sessions, genre_map)
    personalized_sampler = make_personalized_explore_sampler(transition_table, user_genre_profiles, genre_map, genre_pop_sampler, genre_boost=args.genre_boost)
    rng = np.random.default_rng(args.seed)
    logger.info(f'Building synthetic user_sessions for alpha={args.ratio} (burn_in_sessions={args.burn_in_sessions}, actr_alpha={args.actr_alpha}) ...')
    new_user_sessions = build_synthetic_user_sessions_mixture(user_sessions, args.ratio, personalized_sampler, args.burn_in_sessions, rng, args.actr_alpha, genre_map=genre_map, genre_boost=args.genre_boost)
    achieved = legacy_mod.check_achieved_ratio(new_user_sessions, args.ratio, n_test=args.n_test_sessions, n_valid=args.n_valid_sessions)
    logger.info(f'Achieved RepRatio_truth (test period): {achieved:.4f} (target={args.ratio:.4f})')
    collapse_stats = compute_collapse_stats(new_user_sessions)
    logger.info(f'Collapse check (max single-track share over last {COLLAPSE_CHECK_WINDOW} slots): {collapse_stats}')
    if args.check_users is not None:
        logger.info('--check_users given, skipping output')
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    out_sessions_path = out_dir / 'user_sessions.pkl'
    logger.info(f'Saving synthetic user_sessions -> {out_sessions_path} ...')
    with open(out_sessions_path, 'wb') as f:
        pickle.dump(new_user_sessions, f)
    for sid_type in args.sid_types:
        src = processed_dir / f'index_{sid_type}.json'
        dst = out_dir / f'index_{sid_type}.json'
        if src.exists():
            shutil.copyfile(src, dst)
            logger.info(f'  copied {src.name} -> {dst}')
        else:
            logger.warning(f'  {src} does not exist (skip)')
    meta = {'target_ratio': args.ratio, 'achieved_ratio': achieved, 'seed': args.seed, 'actr_alpha': args.actr_alpha, 'burn_in_sessions': args.burn_in_sessions, 'n_test_sessions': args.n_test_sessions, 'n_valid_sessions': args.n_valid_sessions, 'collapse_stats': collapse_stats, 'method': 'mixture_full_regeneration'}
    with open(out_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f'Done. Synthetic dataset ready at {out_dir}')
if __name__ == '__main__':
    main()
