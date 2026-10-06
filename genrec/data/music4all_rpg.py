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

def build_item_mapping_from_sid(sid_index: Dict[str, List[int]], user_sessions: Dict, min_sessions: int=MIN_SESSIONS, fast: bool=False) -> Dict[str, int]:
    user_ids = sorted(user_sessions.keys())
    if fast:
        user_ids = user_ids[:200]
    seen: Dict[str, int] = {}
    for uid in user_ids:
        sessions = user_sessions[uid]
        if len(sessions) < min_sessions:
            continue
        for sess in sessions:
            for tid in sess['track_ids']:
                if tid in sid_index and tid not in seen:
                    seen[tid] = len(seen) + 1
    return seen

def build_item_id2tokens(item_mapping: Dict[str, int], sid_index: Dict[str, List[int]], codebook_size: int=256) -> torch.Tensor:
    n_codebook = len(next(iter(sid_index.values())))
    n_items = max(item_mapping.values()) if item_mapping else 0
    tokens = torch.zeros(n_items + 1, n_codebook, dtype=torch.long)
    for track_id, item_id in item_mapping.items():
        codes = sid_index.get(track_id)
        if codes is None:
            continue
        for d, code in enumerate(codes):
            tokens[item_id, d] = code + d * codebook_size + 1
    return tokens

def _flatten_items(sessions: List[dict], item_mapping: Dict[str, int], max_tokens: Optional[int]=None) -> List[int]:
    flat = []
    for sess in sessions:
        for tid in sess['track_ids']:
            if tid in item_mapping:
                flat.append(item_mapping[tid])
    if max_tokens is not None:
        flat = flat[-max_tokens:]
    return flat

def _session_items(session: dict, item_mapping: Dict[str, int], max_items: int=K_TARGET) -> Tuple[List[int], List[str]]:
    item_ids, track_ids = ([], [])
    for tid in session['track_ids']:
        if tid in item_mapping:
            item_ids.append(item_mapping[tid])
            track_ids.append(tid)
        if len(item_ids) >= max_items:
            break
    return (item_ids, track_ids)

class Music4AllRPGDataset(Dataset):

    def __init__(self, root: str=DEFAULT_PROCESSED_DIR, sid_type: str='content', train_test_split: str='train', l_history: int=L_HISTORY, k_target: int=K_TARGET, min_sessions: int=MIN_SESSIONS, fast: bool=False, max_users: Optional[int]=None, user_sample_seed: int=42, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, codebook_size: int=256) -> None:
        self.root = root
        self.train_test_split = train_test_split
        self.l_history = l_history
        self.k_target = k_target
        self.min_sessions = min_sessions
        self.fast = fast
        self.n_test_sessions = n_test_sessions
        self.n_valid_sessions = n_valid_sessions
        self.train_step = train_step
        self.codebook_size = codebook_size
        sessions_path = Path(root) / 'user_sessions.pkl'
        sid_path = Path(root) / f'index_{sid_type}.json'
        with open(sessions_path, 'rb') as f:
            user_sessions = pickle.load(f)
        with open(sid_path) as f:
            self._sid_index: Dict[str, List[int]] = json.load(f)
        self.n_codebook = len(next(iter(self._sid_index.values())))
        self._max_history_tokens = l_history * k_target
        self._user_ids = sorted((uid for uid, sess in user_sessions.items() if len(sess) >= min_sessions))
        if fast:
            self._user_ids = self._user_ids[:200]
        elif max_users is not None and len(self._user_ids) > max_users:
            import random as _random
            rng = _random.Random(user_sample_seed)
            self._user_ids = sorted(rng.sample(self._user_ids, max_users))
        self._user_sessions = user_sessions
        self.item_mapping = build_item_mapping_from_sid(self._sid_index, user_sessions, min_sessions=min_sessions, fast=fast)
        if fast or max_users is not None:
            uid_set = set(self._user_ids)
            self.item_mapping = {tid: iid for tid, iid in self.item_mapping.items() if any((tid in {t for sess in user_sessions[u] for t in sess['track_ids']} for u in uid_set))}
            self.item_mapping = {t: i + 1 for i, t in enumerate(sorted(self.item_mapping))}
        self.num_items = max(self.item_mapping.values()) if self.item_mapping else 0
        self.id_to_track = {v: k for k, v in self.item_mapping.items()}
        self.item_id2tokens = build_item_id2tokens(self.item_mapping, self._sid_index, codebook_size)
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
        print(f'[Music4AllRPG] {self.train_test_split}: {len(self.samples)} samples, {n_users} users, {self.num_items} items')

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
                history_flat = _flatten_items(history_sessions, self.item_mapping, self._max_history_tokens)
                if not history_flat:
                    continue
                target_items, _ = _session_items(target_session, self.item_mapping, self.k_target)
                for j, tgt_item in enumerate(target_items):
                    preceding = target_items[:j]
                    inp = (history_flat + preceding)[-self._max_history_tokens:]
                    if not inp:
                        continue
                    self.samples.append({'user_id': uid, 'input_ids': inp, 'label': tgt_item})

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
                history_track_set = {tid for s in sessions[:target_idx] for tid in s['track_ids']}
                history_flat = _flatten_items(history_sessions, self.item_mapping, self._max_history_tokens)
                if not history_flat:
                    continue
                target_items, target_tids = _session_items(target_session, self.item_mapping, self.k_target)
                if not target_items:
                    continue
                is_repeat_flags = [tid in history_track_set for tid in target_tids]
                self.samples.append({'user_id': f'{uid}@{sess_i}', 'input_ids': history_flat, 'target_track_ids': target_tids, 'is_repeat_flags': is_repeat_flags})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

def music4all_rpg_train_collate(batch: List[dict], max_seq_len: int) -> Dict:
    input_ids_list = [s['input_ids'] for s in batch]
    labels_list = [s['label'] for s in batch]
    seq_lens = [min(len(ids), max_seq_len) for ids in input_ids_list]
    max_len = max(seq_lens)
    padded_inp, attn_masks, padded_labels = ([], [], [])
    for ids, sl, lbl in zip(input_ids_list, seq_lens, labels_list):
        ids = ids[-sl:]
        pad = max_len - sl
        padded_inp.append(ids + [0] * pad)
        attn_masks.append([1] * sl + [0] * pad)
        padded_labels.append([-100] * (sl - 1) + [lbl] + [-100] * pad)
    return {'input_ids': torch.tensor(padded_inp, dtype=torch.long), 'attention_mask': torch.tensor(attn_masks, dtype=torch.long), 'labels': torch.tensor(padded_labels, dtype=torch.long), 'seq_lens': torch.tensor(seq_lens, dtype=torch.long)}

def music4all_rpg_eval_collate(batch: List[dict], max_seq_len: int) -> Dict:
    input_ids_list = [s['input_ids'] for s in batch]
    seq_lens = [min(len(ids), max_seq_len) for ids in input_ids_list]
    max_len = max(seq_lens)
    padded_inp, attn_masks = ([], [])
    for ids, sl in zip(input_ids_list, seq_lens):
        ids = ids[-sl:]
        pad = max_len - sl
        padded_inp.append(ids + [0] * pad)
        attn_masks.append([1] * sl + [0] * pad)
    return {'input_ids': torch.tensor(padded_inp, dtype=torch.long), 'attention_mask': torch.tensor(attn_masks, dtype=torch.long), 'seq_lens': torch.tensor(seq_lens, dtype=torch.long), 'user_ids': [s['user_id'] for s in batch], 'target_track_ids': [s['target_track_ids'] for s in batch], 'is_repeat_flags': [s['is_repeat_flags'] for s in batch]}
