import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from genrec.data.schemas import SeqData
DEFAULT_PROCESSED_DIR = 'processed'
L_HISTORY = 20
K_TARGET = 10
MIN_SESSIONS = 50

def _sids_from_session(session: dict, sid_index: Dict[str, List[int]], max_items: int=K_TARGET) -> Tuple[List[List[int]], List[str]]:
    sids, valid_ids = ([], [])
    for tid in session['track_ids']:
        if tid in sid_index:
            sids.append(sid_index[tid])
            valid_ids.append(tid)
        if len(sids) >= max_items:
            break
    return (sids, valid_ids)

def _flat_sids(sessions: List[dict], sid_index: Dict[str, List[int]], max_tokens: Optional[int]=None) -> List[int]:
    flat = []
    for sess in sessions:
        for tid in sess['track_ids']:
            if tid in sid_index:
                flat.extend(sid_index[tid])
    if max_tokens is not None:
        flat = flat[-max_tokens:]
    return flat

def _flat_sids_and_track_ids(sessions: List[dict], sid_index: Dict[str, List[int]], max_tokens: Optional[int]=None) -> Tuple[List[int], List[str]]:
    flat: List[int] = []
    tids: List[str] = []
    for sess in sessions:
        for tid in sess['track_ids']:
            if tid in sid_index:
                flat.extend(sid_index[tid])
                tids.append(tid)
    if max_tokens is not None:
        n_layers = len(next(iter(sid_index.values())))
        n_items = max_tokens // n_layers
        flat = flat[-max_tokens:]
        tids = tids[-n_items:]
    return (flat, tids)

def history_track_id_set(sessions: List[dict], target_idx: int) -> frozenset:
    return frozenset((tid for s in sessions[:target_idx] for tid in s['track_ids']))

class Music4AllTIGERDataset(Dataset):

    def __init__(self, root: str=DEFAULT_PROCESSED_DIR, sid_type: str='content', train_test_split: str='train', l_history: int=L_HISTORY, k_target: int=K_TARGET, min_sessions: int=MIN_SESSIONS, fast: bool=False, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, pretrained_rqvae_path: Optional[str]=None, max_seq_len: Optional[int]=None, max_users: Optional[int]=None, user_sample_seed: int=42) -> None:
        self.root = root
        self.sid_type = sid_type
        self.train_test_split = train_test_split
        self.l_history = l_history
        self.k_target = k_target
        self.min_sessions = min_sessions
        self.fast = fast
        self.n_test_sessions = n_test_sessions
        self.n_valid_sessions = n_valid_sessions
        self.train_step = train_step
        sessions_path = Path(root) / 'user_sessions.pkl'
        sid_path = Path(root) / f'index_{sid_type}.json'
        with open(sessions_path, 'rb') as f:
            user_sessions = pickle.load(f)
        with open(sid_path) as f:
            self.sid_index: Dict[str, List[int]] = json.load(f)
        sample_sid = next(iter(self.sid_index.values()))
        self.n_layers = len(sample_sid)
        self._max_history_tokens = l_history * k_target * self.n_layers
        self._user_ids = sorted((uid for uid, sess in user_sessions.items() if len(sess) >= min_sessions))
        if fast:
            self._user_ids = self._user_ids[:200]
        elif max_users is not None and len(self._user_ids) > max_users:
            import random as _random
            rng = _random.Random(user_sample_seed)
            self._user_ids = sorted(rng.sample(self._user_ids, max_users))
        self._user_sessions = user_sessions
        track_id_list = sorted(self.sid_index.keys())
        self.codebooks = np.array([self.sid_index[tid] for tid in track_id_list], dtype=np.int64)
        self.track_id_list = track_id_list
        self.track_to_idx = {tid: i for i, tid in enumerate(track_id_list)}
        self._build_samples()

    def _build_samples(self) -> None:
        self.samples: List[dict] = []
        if self.train_test_split == 'train':
            self._build_train()
        elif self.train_test_split == 'valid':
            self._build_eval('valid')
        else:
            self._build_eval('test')
        if self.train_test_split == 'train':
            n_users = len({s['user_id'] for s in self.samples})
        else:
            n_users = len({str(s['user_id']).split('@')[0] for s in self.samples})
        print(f'[Music4AllTIGER] sid_type={self.sid_type} {self.train_test_split}: {len(self.samples)} samples, {n_users} users')

    def _build_train(self) -> None:
        cutoff = self.n_test_sessions + self.n_valid_sessions
        for uid in self._user_ids:
            sessions = self._user_sessions[uid]
            n = len(sessions)
            train_end = n - cutoff
            if train_end < 1:
                continue
            for i in range(1, train_end, self.train_step):
                target_session = sessions[i]
                start = max(0, i - self.l_history)
                history_sessions = sessions[start:i]
                full_history_track_set = history_track_id_set(sessions, i)
                history_flat, history_track_ids = _flat_sids_and_track_ids(history_sessions, self.sid_index, self._max_history_tokens)
                if not history_flat:
                    continue
                target_sids, valid_target_ids = _sids_from_session(target_session, self.sid_index, self.k_target)
                for sid, tid in zip(target_sids, valid_target_ids):
                    self.samples.append({'user_id': uid, 'history_flat': history_flat, 'history_track_ids': history_track_ids, 'target_sid': sid, 'target_track_id': tid, 'is_repeat': tid in full_history_track_set})

    def _build_eval(self, split: str) -> None:
        cutoff = self.n_test_sessions + self.n_valid_sessions
        for uid in self._user_ids:
            sessions = self._user_sessions[uid]
            n = len(sessions)
            if n < cutoff + 1:
                continue
            if split == 'test':
                target_indices = range(n - self.n_test_sessions, n)
            else:
                target_indices = range(n - cutoff, n - self.n_test_sessions)
            for sess_i, target_idx in enumerate(target_indices):
                start_idx = max(0, target_idx - self.l_history)
                history_sessions = sessions[start_idx:target_idx]
                target_session = sessions[target_idx]
                full_history_track_set = history_track_id_set(sessions, target_idx)
                history_flat, history_track_ids = _flat_sids_and_track_ids(history_sessions, self.sid_index, self._max_history_tokens)
                if not history_flat:
                    continue
                target_sids, valid_target_ids = _sids_from_session(target_session, self.sid_index, self.k_target)
                if not target_sids:
                    continue
                is_repeat_flags = [tid in full_history_track_set for tid in valid_target_ids]
                self.samples.append({'user_id': f'{uid}@{sess_i}', 'history_flat': history_flat, 'history_track_ids': history_track_ids, 'target_sids': target_sids, 'target_track_ids': valid_target_ids, 'is_repeat_flags': is_repeat_flags, 'user_history_set': full_history_track_set})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SeqData:
        s = self.samples[idx]
        if self.train_test_split == 'train':
            return SeqData(user_id=s['user_id'], item_ids=s['history_flat'], target_ids=s['target_sid'])
        else:
            return SeqData(user_id=s['user_id'], item_ids=s['history_flat'], target_ids=s['target_sids'][0] if s['target_sids'] else [0] * self.n_layers)

    def get_eval_meta(self, idx: int) -> dict:
        return self.samples[idx]

    def get_history_track_id_set(self, uid: str, target_idx: int) -> frozenset:
        return history_track_id_set(self._user_sessions[uid], target_idx)

    @property
    def n_eval_sessions(self) -> int:
        return len(self.samples)
