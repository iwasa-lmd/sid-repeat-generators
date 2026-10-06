import pickle
from pathlib import Path

import numpy as np
import torch

from genrec.data.music4all_session import build_item_mapping

CB, D = 256, 4


def catalog_item_ids(processed_dir, min_sessions=50):
    with open(Path(processed_dir) / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    return set(build_item_mapping(sessions, min_sessions=min_sessions))


class TrieProcessor:

    def __init__(self, sids, dev):
        sids = np.array(sorted(sids), dtype=np.int64)
        self.dev = dev
        self.m0 = torch.zeros(CB, dtype=torch.bool)
        self.m0[sids[:, 0]] = True
        k1 = sids[:, 0]
        self.m1 = torch.zeros(CB, CB, dtype=torch.bool)
        self.m1[k1, sids[:, 1]] = True
        k2 = sids[:, 0] * CB + sids[:, 1]
        u2 = np.unique(k2)
        self.l2 = torch.full((CB * CB,), -1, dtype=torch.long)
        self.l2[torch.tensor(u2)] = torch.arange(len(u2))
        self.m2 = torch.zeros(len(u2), CB, dtype=torch.bool)
        self.m2[self.l2[torch.tensor(k2)], sids[:, 2]] = True
        k3 = k2 * CB + sids[:, 2]
        u3 = np.unique(k3)
        self.l3 = torch.full((CB ** 3,), -1, dtype=torch.int32)
        self.l3[torch.tensor(u3)] = torch.arange(len(u3), dtype=torch.int32)
        self.m3 = torch.zeros(len(u3), CB, dtype=torch.bool)
        self.m3[self.l3[torch.tensor(k3)].long(), sids[:, 3]] = True
        for n in ('m0', 'm1', 'l2', 'm2', 'l3', 'm3'):
            setattr(self, n, getattr(self, n).to(dev))

    def __call__(self, step, logits, decoder_input_ids):
        j = step
        codes = [decoder_input_ids[:, t + 1] - (t * CB + 1) for t in range(j)]
        if j == 0:
            allow = self.m0.unsqueeze(0).expand(logits.size(0), -1)
        elif j == 1:
            allow = self.m1[codes[0]]
        elif j == 2:
            allow = self.m2[self.l2[codes[0] * CB + codes[1]]]
        else:
            allow = self.m3[self.l3[(codes[0] * CB + codes[1]) * CB + codes[2]].long()]
        out = torch.full_like(logits, float('-inf'))
        sl = slice(j * CB + 1, j * CB + 1 + CB)
        out[:, sl] = torch.where(allow, logits[:, sl], torch.full_like(logits[:, sl], float('-inf')))
        return out


class ChainedProcessor:

    def __init__(self, *procs):
        self.procs = [p for p in procs if p is not None]

    def __call__(self, step, logits, decoder_input_ids):
        for p in self.procs:
            logits = p(step, logits, decoder_input_ids)
        return logits


def combine(*procs):
    procs = [p for p in procs if p is not None]
    if not procs:
        return None
    return procs[0] if len(procs) == 1 else ChainedProcessor(*procs)


def build_catalog_processor(sid_index, processed_dir, min_sessions, device):
    catalog = catalog_item_ids(processed_dir, min_sessions)
    allowed = {tuple((int(c) for c in sid_index[t])) for t in sid_index if t in catalog}
    return TrieProcessor(allowed, device)
