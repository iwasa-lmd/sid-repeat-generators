import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional
from torch.utils.data import Dataset
from genrec.data.music4all_tiger import history_track_id_set
from genrec.data.schemas import DigerSeqData
DEFAULT_PROCESSED_DIR = 'processed'
L_HISTORY = 20
K_TARGET = 10
MIN_SESSIONS = 50

def _track_ids_from_session(session: dict, track_to_row: Dict[str, int], max_items: int=K_TARGET) -> List[str]:
    valid_ids = []
    for tid in session['track_ids']:
        if tid in track_to_row:
            valid_ids.append(tid)
        if len(valid_ids) >= max_items:
            break
    return valid_ids

def _flat_track_ids(sessions: List[dict], track_to_row: Dict[str, int], max_items: Optional[int]=None) -> List[str]:
    flat: List[str] = []
    for sess in sessions:
        for tid in sess['track_ids']:
            if tid in track_to_row:
                flat.append(tid)
    if max_items is not None:
        flat = flat[-max_items:]
    return flat

class Music4AllDIGERDataset(Dataset):

    def __init__(self, root: str=DEFAULT_PROCESSED_DIR, train_test_split: str='train', l_history: int=L_HISTORY, k_target: int=K_TARGET, min_sessions: int=MIN_SESSIONS, fast: bool=False, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, max_users: Optional[int]=None, user_sample_seed: int=42, content_features_path: str='processed/music4all_features.pt', content_track_ids_path: str='processed/music4all_track_ids.json') -> None:
        self.root = root
        self.train_test_split = train_test_split
        self.l_history = l_history
        self.k_target = k_target
        self.min_sessions = min_sessions
        self.fast = fast
        self.n_test_sessions = n_test_sessions
        self.n_valid_sessions = n_valid_sessions
        self.train_step = train_step
        self.max_history_items = l_history * k_target
        sessions_path = Path(root) / 'user_sessions.pkl'
        with open(sessions_path, 'rb') as f:
            user_sessions = pickle.load(f)
        with open(content_track_ids_path) as f:
            self.track_id_list: List[str] = json.load(f)
        self.track_to_row: Dict[str, int] = {tid: i for i, tid in enumerate(self.track_id_list)}
        self.content_features_path = content_features_path
        self._user_ids = sorted((uid for uid, sess in user_sessions.items() if len(sess) >= min_sessions))
        if fast:
            self._user_ids = self._user_ids[:200]
        elif max_users is not None and len(self._user_ids) > max_users:
            import random as _random
            rng = _random.Random(user_sample_seed)
            self._user_ids = sorted(rng.sample(self._user_ids, max_users))
        self._user_sessions = user_sessions
        self._build_samples()

    def _build_samples(self) -> None:
        self.samples: List[DigerSeqData] = []
        if self.train_test_split == 'train':
            self._build_train()
        elif self.train_test_split == 'valid':
            self._build_eval('valid')
        else:
            self._build_eval('test')
        if self.train_test_split == 'train':
            n_users = len({s.user_id for s in self.samples})
        else:
            n_users = len({str(s.user_id).split('@')[0] for s in self.samples})
        print(f'[Music4AllDIGER] {self.train_test_split}: {len(self.samples)} samples, {n_users} users')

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
                history_track_ids = _flat_track_ids(history_sessions, self.track_to_row, self.max_history_items)
                if not history_track_ids:
                    continue
                target_track_ids = _track_ids_from_session(target_session, self.track_to_row, self.k_target)
                for tid in target_track_ids:
                    self.samples.append(DigerSeqData(user_id=uid, history_track_ids=history_track_ids, target_track_ids=[tid], is_repeat_flags=[tid in full_history_track_set]))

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
                history_track_ids = _flat_track_ids(history_sessions, self.track_to_row, self.max_history_items)
                if not history_track_ids:
                    continue
                target_track_ids = _track_ids_from_session(target_session, self.track_to_row, self.k_target)
                if not target_track_ids:
                    continue
                is_repeat_flags = [tid in full_history_track_set for tid in target_track_ids]
                self.samples.append(DigerSeqData(user_id=f'{uid}@{sess_i}', history_track_ids=history_track_ids, target_track_ids=target_track_ids, is_repeat_flags=is_repeat_flags))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> DigerSeqData:
        return self.samples[idx]
