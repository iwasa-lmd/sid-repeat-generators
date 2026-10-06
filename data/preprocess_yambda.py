import argparse
import logging
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
YAMBDA_DIR = Path('data/raw/yandex___yambda/flat-multievent-50m/0.0.0/dd6f3a19eef5866e346c3270e098baa641a44948')
SHARDS = ['yambda-train-00000-of-00003.arrow', 'yambda-train-00001-of-00003.arrow', 'yambda-train-00002-of-00003.arrow']

def load_raw(data_dir: Path) -> pd.DataFrame:
    logger.info('Loading Arrow shards ...')
    batches = []
    for shard in SHARDS:
        with pa.memory_map(str(data_dir / shard), 'r') as src:
            for batch in ipc.open_stream(src):
                batches.append(batch)
    df = pa.Table.from_batches(batches).to_pandas()
    logger.info(f"  {len(df):,} total events, {df['uid'].nunique():,} users")
    return df

def sessionize(listens: pd.DataFrame, gap_seconds: int) -> pd.DataFrame:
    logger.info(f'Sessionizing with gap={gap_seconds // 60}min ...')
    listens = listens.sort_values(['uid', 'timestamp']).reset_index(drop=True)
    listens['prev_ts'] = listens.groupby('uid')['timestamp'].shift(1)
    listens['prev_uid'] = listens['uid'].shift(1)
    listens['gap'] = listens['timestamp'] - listens['prev_ts']
    listens['new_session'] = (listens['uid'] != listens['prev_uid']) | listens['gap'].isna() | (listens['gap'] >= gap_seconds)
    listens['session_id'] = listens.groupby('uid')['new_session'].cumsum().astype(int)
    return listens

def build_user_sessions(listens: pd.DataFrame, gap_seconds: int, min_item_sessions: int, min_tracks_per_session: int, min_sessions: int, k_target: int) -> dict:
    listens = sessionize(listens, gap_seconds)
    sess_counts = listens.groupby(['uid', 'session_id'])['item_id'].count().reset_index(name='n')
    valid_sess = sess_counts[sess_counts['n'] >= min_tracks_per_session]
    user_n_sess = valid_sess.groupby('uid')['session_id'].count()
    users_ok = user_n_sess[user_n_sess >= min_sessions].index
    fl = listens[listens['uid'].isin(users_ok)]
    logger.info(f"After user filter: {fl['uid'].nunique():,} users, {len(fl):,} events")
    item_sess = fl.groupby('item_id')['session_id'].nunique()
    valid_items = item_sess[item_sess >= min_item_sessions].index
    fl = fl[fl['item_id'].isin(valid_items)]
    logger.info(f"After item filter (>={min_item_sessions} sess): {fl['item_id'].nunique():,} items, {len(fl):,} events")
    sess_counts2 = fl.groupby(['uid', 'session_id'])['item_id'].count().reset_index(name='n')
    valid_sess2 = sess_counts2[sess_counts2['n'] >= min_tracks_per_session]
    user_n_sess2 = valid_sess2.groupby('uid')['session_id'].count()
    users_final = user_n_sess2[user_n_sess2 >= min_sessions].index
    fl = fl[fl['uid'].isin(users_final)]
    logger.info(f"After re-filter: {fl['uid'].nunique():,} users")
    logger.info(f'Building user_sessions (k_target={k_target}) ...')
    valid_sid_set = set(zip(valid_sess2[valid_sess2['uid'].isin(users_final)]['uid'], valid_sess2[valid_sess2['uid'].isin(users_final)]['session_id']))
    user_sessions = {}
    for uid, u_df in fl.groupby('uid'):
        sessions_list = []
        for sid, s_df in u_df.groupby('session_id'):
            if (uid, sid) not in valid_sid_set:
                continue
            s_df = s_df.sort_values('timestamp')
            track_ids = [str(iid) for iid in s_df['item_id'].tolist()[:k_target]]
            timestamps = s_df['timestamp'].tolist()[:k_target]
            sessions_list.append({'track_ids': track_ids, 'timestamps': timestamps, 'session_id': int(sid)})
        if len(sessions_list) >= min_sessions:
            user_sessions[int(uid)] = sessions_list
    logger.info(f'Final: {len(user_sessions):,} users, {sum((len(v) for v in user_sessions.values())):,} sessions')
    return user_sessions

def print_stats(user_sessions: dict, k_target: int, n_test: int, n_valid: int, train_step: int):
    n_users = len(user_sessions)
    sess_counts = [len(v) for v in user_sessions.values()]
    all_items = set((tid for v in user_sessions.values() for s in v for tid in s['track_ids']))
    logger.info('=== Final dataset statistics ===')
    logger.info(f'Users: {n_users:,}')
    logger.info(f'Items: {len(all_items):,}')
    logger.info(f'Sessions/user: mean={np.mean(sess_counts):.0f}, median={np.median(sess_counts):.0f}, min={min(sess_counts)}, max={max(sess_counts)}')
    cutoff = n_test + n_valid
    train_samples = sum((max(0, (c - cutoff - 1) // train_step + 1) for c in sess_counts))
    logger.info(f'Train samples (step={train_step}): ~{train_samples:,}')
    logger.info(f'Valid samples: {n_users * n_valid:,}')
    logger.info(f'Test  samples: {n_users * n_test:,}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output_dir', default='processed/yambda')
    p.add_argument('--gap_minutes', type=int, default=20)
    p.add_argument('--min_item_sessions', type=int, default=20)
    p.add_argument('--min_tracks_per_session', type=int, default=5)
    p.add_argument('--min_sessions', type=int, default=50)
    p.add_argument('--k_target', type=int, default=10)
    p.add_argument('--n_test_sessions', type=int, default=10)
    p.add_argument('--n_valid_sessions', type=int, default=5)
    p.add_argument('--train_step', type=int, default=5)
    p.add_argument('--data_dir', default=str(YAMBDA_DIR))
    args = p.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw(Path(args.data_dir))
    listens = df[df['event_type'] == 'listen'].copy()
    logger.info(f'Listen events: {len(listens):,}')
    user_sessions = build_user_sessions(listens, gap_seconds=args.gap_minutes * 60, min_item_sessions=args.min_item_sessions, min_tracks_per_session=args.min_tracks_per_session, min_sessions=args.min_sessions, k_target=args.k_target)
    print_stats(user_sessions, k_target=args.k_target, n_test=args.n_test_sessions, n_valid=args.n_valid_sessions, train_step=args.train_step)
    out_path = output_dir / 'user_sessions.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(user_sessions, f)
    logger.info(f'Saved → {out_path}')
if __name__ == '__main__':
    main()
