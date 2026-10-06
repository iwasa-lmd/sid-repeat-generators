import numpy as np
import torch
from genrec.decode.trie_constrained import ValidSIDTrieLogitProcessor

class OracleC1TrieLogitProcessor(ValidSIDTrieLogitProcessor):

    def __init__(self, *args, batch_forced_c1=None, **kwargs):
        super().__init__(*args, **kwargs)
        forced = list(batch_forced_c1) if batch_forced_c1 is not None else [None] * self.batch_size
        norm = []
        for f in forced:
            if f is None:
                norm.append(None)
            elif isinstance(f, (int, np.integer)):
                norm.append({int(f)})
            else:
                norm.append({int(x) for x in f})
        self.batch_forced_c1 = norm
        self.forced_step0_count = 0
        self.forced_c1_not_in_trie_count = 0

    def __call__(self, step, logits, decoder_input_ids):
        if step != 0 or all((f is None for f in self.batch_forced_c1)):
            return super().__call__(step, logits, decoder_input_ids)
        B = self.batch_size
        K = self.num_beams
        n_rows, vocab = logits.shape
        all_c1 = self.prefix_to_next.get(tuple(), set())
        allow_mask_np = np.zeros((n_rows, vocab), dtype=bool)
        for b in range(B):
            forced = self.batch_forced_c1[b]
            if forced is None:
                codes = all_c1
            else:
                self.forced_step0_count += 1
                codes = forced & all_c1
                if not codes:
                    self.forced_c1_not_in_trie_count += 1
                    codes = all_c1
            for k in range(K):
                idx = b * K + k
                if idx >= n_rows:
                    break
                for c in codes:
                    off = c + 1
                    if 0 <= off < vocab:
                        allow_mask_np[idx, off] = True
        allow_mask = torch.from_numpy(allow_mask_np).to(logits.device)
        return torch.where(allow_mask, logits, torch.full_like(logits, float('-inf')))
