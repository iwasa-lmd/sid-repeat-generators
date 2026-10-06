import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset
DEFAULT_PROCESSED_DIR = 'processed'
L_HISTORY = 20
K_TARGET = 10
MIN_SESSIONS = 50

def build_item_mapping(user_sessions: Dict, min_sessions: int=MIN_SESSIONS, fast: bool=False) -> Dict[str, int]:
    seen: Dict[str, int] = {}
    user_ids = sorted(user_sessions.keys())
    if fast:
        user_ids = user_ids[:200]
    for uid in user_ids:
        sessions = user_sessions[uid]
        if len(sessions) < min_sessions:
            continue
        for sess in sessions:
            for tid in sess['track_ids']:
                if tid not in seen:
                    seen[tid] = len(seen) + 1
    return seen

def build_train_only_sessions(user_sessions: Dict, n_test_sessions: int=10, n_valid_sessions: int=5) -> Dict:
    cutoff = n_test_sessions + n_valid_sessions
    train_only: Dict = {}
    for uid, sessions in user_sessions.items():
        train_end = len(sessions) - cutoff
        if train_end >= 1:
            train_only[uid] = sessions[:train_end]
    return train_only

def _flatten_sessions(sessions: List[dict], item_mapping: Dict[str, int], max_tokens: Optional[int]=None) -> List[int]:
    flat = []
    for sess in sessions:
        for tid in sess['track_ids']:
            if tid in item_mapping:
                flat.append(item_mapping[tid])
    if max_tokens is not None:
        flat = flat[-max_tokens:]
    return flat

def _session_to_items(session: dict, item_mapping: Dict[str, int], max_items: int=K_TARGET) -> List[int]:
    items = []
    for tid in session['track_ids']:
        if tid in item_mapping:
            items.append(item_mapping[tid])
        if len(items) >= max_items:
            break
    return items

def _is_repeat_flags(target_session: dict, history_track_set: set, item_mapping: Dict[str, int], max_items: int=K_TARGET) -> Tuple[List[str], List[bool]]:
    target_ids = []
    flags = []
    for tid in target_session['track_ids']:
        if tid in item_mapping:
            target_ids.append(tid)
            flags.append(tid in history_track_set)
        if len(target_ids) >= max_items:
            break
    return (target_ids, flags)

class Music4AllSASRecDataset(Dataset):

    def __init__(self, root: str=DEFAULT_PROCESSED_DIR, train_test_split: str='train', l_history: int=L_HISTORY, k_target: int=K_TARGET, min_sessions: int=MIN_SESSIONS, fast: bool=False, item_mapping: Optional[Dict[str, int]]=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, max_users: Optional[int]=None, user_sample_seed: int=42) -> None:
        self.root = root
        self.train_test_split = train_test_split
        self.l_history = l_history
        self.k_target = k_target
        self.min_sessions = min_sessions
        self.fast = fast
        self.n_test_sessions = n_test_sessions
        self.n_valid_sessions = n_valid_sessions
        self.train_step = train_step
        sessions_path = Path(root) / 'user_sessions.pkl'
        with open(sessions_path, 'rb') as f:
            self._user_sessions = pickle.load(f)
        self._user_ids = sorted((uid for uid, sess in self._user_sessions.items() if len(sess) >= min_sessions))
        if fast:
            self._user_ids = self._user_ids[:200]
        elif max_users is not None and len(self._user_ids) > max_users:
            import random as _random
            rng = _random.Random(user_sample_seed)
            self._user_ids = sorted(rng.sample(self._user_ids, max_users))
        if item_mapping is not None:
            self.item_mapping = item_mapping
        else:
            self.item_mapping = build_item_mapping(self._user_sessions, min_sessions=min_sessions, fast=fast)
        self.num_items = max(self.item_mapping.values()) if self.item_mapping else 0
        self.id_to_track: Dict[int, str] = {v: k for k, v in self.item_mapping.items()}
        self._max_history_tokens = l_history * k_target
        self._build_samples()

    def _build_samples(self) -> None:
        self.samples: List[dict] = []
        if self.train_test_split == 'train':
            self._build_train_samples()
        elif self.train_test_split == 'valid':
            self._build_eval_samples('valid')
        else:
            self._build_eval_samples('test')
        if self.train_test_split == 'train':
            n_users = len({s['user_id'] for s in self.samples})
        else:
            n_users = len({str(s['user_id']).split('@')[0] for s in self.samples})
        print(f'[Music4AllSASRec] {self.train_test_split}: {len(self.samples)} samples, {n_users} users, {self.num_items} items')

    def _build_train_samples(self) -> None:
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
                history_track_set = {tid for s in history_sessions for tid in s['track_ids']}
                history_flat = _flatten_sessions(history_sessions, self.item_mapping, self._max_history_tokens)
                if not history_flat:
                    continue
                target_track_ids, is_repeat = _is_repeat_flags(target_session, history_track_set, self.item_mapping, self.k_target)
                if not target_track_ids:
                    continue
                self.samples.append({'user_id': uid, 'history': history_flat, 'target_items': [self.item_mapping[t] for t in target_track_ids], 'target_track_ids': target_track_ids, 'is_repeat_flags': is_repeat})

    def _build_eval_samples(self, split: str) -> None:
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
                history_track_set = {tid for s in sessions[:target_idx] for tid in s['track_ids']}
                history_flat = _flatten_sessions(history_sessions, self.item_mapping, self._max_history_tokens)
                if not history_flat:
                    continue
                target_track_ids, is_repeat = _is_repeat_flags(target_session, history_track_set, self.item_mapping, self.k_target)
                if not target_track_ids:
                    continue
                self.samples.append({'user_id': f'{uid}@{sess_i}', 'history': history_flat, 'target_items': [self.item_mapping[t] for t in target_track_ids], 'target_track_ids': target_track_ids, 'is_repeat_flags': is_repeat})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

def music4all_sasrec_train_collate(batch: List[dict], max_seq_len: int=L_HISTORY * K_TARGET, num_items: int=0) -> Dict[str, torch.Tensor]:
    import random
    input_seqs, target_seqs = ([], [])
    for sample in batch:
        hist = sample['history']
        tgts = sample['target_items']
        full_seq = hist + tgts
        if len(full_seq) < 2:
            continue
        input_seqs.append(full_seq[:-1])
        target_seqs.append(full_seq[1:])
    if not input_seqs:
        dummy = torch.zeros(1, max_seq_len, dtype=torch.long)
        return {'input_ids': dummy, 'targets': dummy}
    max_len = min(max((len(s) for s in input_seqs)), max_seq_len)
    inp_padded, tgt_padded = ([], [])
    for inp, tgt in zip(input_seqs, target_seqs):
        if len(inp) > max_len:
            inp = inp[-max_len:]
            tgt = tgt[-max_len:]
        pad = max_len - len(inp)
        inp_padded.append([0] * pad + inp)
        tgt_padded.append([0] * pad + tgt)
    result = {'input_ids': torch.tensor(inp_padded, dtype=torch.long), 'targets': torch.tensor(tgt_padded, dtype=torch.long)}
    if num_items > 0:
        neg_ids = []
        for tgt_seq in tgt_padded:
            neg_seq = []
            for t in tgt_seq:
                if t == 0:
                    neg_seq.append(0)
                else:
                    neg = random.randint(1, num_items)
                    while neg == t:
                        neg = random.randint(1, num_items)
                    neg_seq.append(neg)
            neg_ids.append(neg_seq)
        result['negatives'] = torch.tensor(neg_ids, dtype=torch.long)
    return result

def music4all_sasrec_eval_collate(batch: List[dict], max_seq_len: int=L_HISTORY * K_TARGET) -> Dict:
    histories = [b['history'] for b in batch]
    max_len = min(max((len(h) for h in histories)), max_seq_len)
    input_ids = []
    for hist in histories:
        if len(hist) > max_len:
            hist = hist[-max_len:]
        input_ids.append([0] * (max_len - len(hist)) + hist)
    return {'input_ids': torch.tensor(input_ids, dtype=torch.long), 'user_ids': [b['user_id'] for b in batch], 'target_items': [b['target_items'] for b in batch], 'target_track_ids': [b['target_track_ids'] for b in batch], 'is_repeat_flags': [b['is_repeat_flags'] for b in batch]}
