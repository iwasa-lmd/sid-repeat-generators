import bz2
import json
import logging
import os
import pickle
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
SESSION_GAP_SECONDS = 20 * 60
SESSION_LEN = 10
MIN_SESSIONS = 50
MIN_TRACK_STREAMS = 1500

def _parse_timestamp(ts_str: str) -> float:
    return datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S').timestamp()

def load_listening_events(data_dir: str, valid_track_ids: Optional[Set[str]]=None, max_events: Optional[int]=None) -> pd.DataFrame:
    path = os.path.join(data_dir, 'userid_trackid_timestamp.tsv.bz2')
    logger.info(f'Loading listening events from {path}' + (f' (max {max_events} rows)' if max_events else ''))
    with bz2.open(path, 'rt') as f:
        df = pd.read_csv(f, sep='\t', names=['user_id', 'track_id', 'timestamp'], header=0, dtype={'user_id': np.int64, 'track_id': str}, nrows=max_events)
    if valid_track_ids is not None:
        before = len(df)
        df = df[df['track_id'].isin(valid_track_ids)]
        logger.info(f'Filtered to valid tracks: {len(df)} / {before} events remain')
    logger.info(f'Parsing timestamps ({len(df)} events)…')
    df['timestamp_unix'] = df['timestamp'].map(_parse_timestamp)
    df = df.drop(columns=['timestamp'])
    df = df.sort_values(['user_id', 'timestamp_unix']).reset_index(drop=True)
    return df

def _split_sessions(user_events: pd.DataFrame) -> List[dict]:
    events = user_events.sort_values('timestamp_unix')
    tids = events['track_id'].tolist()
    tss = events['timestamp_unix'].tolist()
    sessions = []
    current_tracks: List[str] = []
    current_ts: List[float] = []
    session_id = 0
    prev_ts: Optional[float] = None
    for tid, ts in zip(tids, tss):
        if prev_ts is not None and ts - prev_ts > SESSION_GAP_SECONDS:
            sessions.append({'track_ids': current_tracks, 'timestamps': current_ts, 'session_id': session_id})
            session_id += 1
            current_tracks = []
            current_ts = []
        if tid not in current_tracks:
            current_tracks.append(tid)
            current_ts.append(ts)
        prev_ts = ts
    if current_tracks:
        sessions.append({'track_ids': current_tracks, 'timestamps': current_ts, 'session_id': session_id})
    return sessions

def build_user_sessions(df: pd.DataFrame, min_sessions: int=MIN_SESSIONS, session_len: int=SESSION_LEN) -> Dict[int, List[dict]]:
    user_sessions: Dict[int, List[dict]] = {}
    for uid, group in df.groupby('user_id', sort=False):
        sessions_raw = _split_sessions(group)
        valid = [s for s in sessions_raw if len(s['track_ids']) >= session_len]
        if len(valid) < min_sessions:
            continue
        truncated = []
        for s in valid:
            truncated.append({'track_ids': s['track_ids'][:session_len], 'timestamps': s['timestamps'][:session_len], 'session_id': s['session_id']})
        user_sessions[int(uid)] = truncated
    logger.info(f'Valid users after session filtering: {len(user_sessions)}')
    return user_sessions

def build_user_track_timestamps(df: pd.DataFrame, valid_users: Optional[Set[int]]=None) -> Dict[int, Dict[str, List[float]]]:
    if valid_users is not None:
        df = df[df['user_id'].isin(valid_users)]
    result: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in df.itertuples(index=False):
        result[row.user_id][row.track_id].append(row.timestamp_unix)
    out: Dict[int, Dict[str, List[float]]] = {}
    for uid, tracks in result.items():
        out[int(uid)] = {tid: sorted(tss) for tid, tss in tracks.items()}
    return out

def filter_tracks_by_stream_count(data_dir: str, min_streams: int=MIN_TRACK_STREAMS) -> Set[str]:
    path = os.path.join(data_dir, 'userid_trackid_count.tsv.bz2')
    logger.info(f'Loading stream counts from {path}')
    with bz2.open(path, 'rt') as f:
        df = pd.read_csv(f, sep='\t', names=['user_id', 'track_id', 'count'], header=0, dtype={'user_id': np.int64, 'track_id': str, 'count': np.int64})
    track_counts = df.groupby('track_id')['count'].sum()
    valid = set(track_counts[track_counts >= min_streams].index)
    logger.info(f'Tracks with >= {min_streams} streams: {len(valid)} / {len(track_counts)}')
    return valid

def load_and_preprocess(data_dir: str, valid_track_ids: Optional[Set[str]]=None, min_sessions: int=MIN_SESSIONS, min_track_streams: int=MIN_TRACK_STREAMS, session_len: int=SESSION_LEN, cache_dir: str='processed', force: bool=False, max_events: Optional[int]=None) -> Tuple[Dict[int, List[dict]], Dict[int, Dict[str, List[float]]]]:
    os.makedirs(cache_dir, exist_ok=True)
    sess_path = os.path.join(cache_dir, 'user_sessions.pkl')
    ts_path = os.path.join(cache_dir, 'user_track_timestamps.pkl')
    if not force and os.path.exists(sess_path) and os.path.exists(ts_path):
        with open(sess_path, 'rb') as f:
            user_sessions = pickle.load(f)
        if len(user_sessions) == 0:
            logger.warning('Cached session data has 0 users — discarding stale cache and recomputing.')
        else:
            logger.info(f'Loading cached session data ({len(user_sessions)} users)')
            with open(ts_path, 'rb') as f:
                user_track_timestamps = pickle.load(f)
            return (user_sessions, user_track_timestamps)
    if valid_track_ids is None:
        valid_track_ids = filter_tracks_by_stream_count(data_dir, min_track_streams)
    df = load_listening_events(data_dir, valid_track_ids=valid_track_ids, max_events=max_events)
    user_sessions = build_user_sessions(df, min_sessions=min_sessions, session_len=session_len)
    valid_users = set(user_sessions.keys())
    user_track_timestamps = build_user_track_timestamps(df, valid_users=valid_users)
    with open(sess_path, 'wb') as f:
        pickle.dump(user_sessions, f)
    with open(ts_path, 'wb') as f:
        pickle.dump(user_track_timestamps, f)
    logger.info(f'Cached session data to {cache_dir}')
    return (user_sessions, user_track_timestamps)

def get_first_listen_events(user_sessions: Dict[int, List[dict]], user_track_timestamps: Dict[int, Dict[str, List[float]]]) -> List[Tuple[int, str, float]]:
    events = []
    for uid, sessions in user_sessions.items():
        seen: Set[str] = set()
        for sess in sessions:
            for tid, ts in zip(sess['track_ids'], sess['timestamps']):
                if tid not in seen:
                    events.append((uid, tid, ts))
                    seen.add(tid)
    return events
