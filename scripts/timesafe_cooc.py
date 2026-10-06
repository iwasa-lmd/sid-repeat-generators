from collections import Counter, defaultdict
import numpy as np

def _add_session(table, tids, prev_last, window):
    if prev_last is not None:
        table[prev_last][tids[0]] += 1
    n = len(tids)
    for i in range(n):
        hi = min(n, i + 1 + max(1, window))
        for j in range(i + 1, hi):
            table[tids[i]][tids[j]] += 1

def sample_cutoff(sessions, user_id, split, n_test, n_valid):
    uid, k = str(user_id).rsplit('@', 1)
    ss = sessions[uid] if uid in sessions else sessions[int(uid)]
    n = len(ss)
    idx = n - n_test + int(k) if split == 'test' else n - n_test - n_valid + int(k)
    return float(ss[idx]['timestamps'][0])

def time_safe_stream(samples, sessions, split, windows, n_test=10, n_valid=5, n_buckets=150):
    cuts = np.array([sample_cutoff(sessions, s['user_id'], split, n_test, n_valid) for s in samples])
    lo, hi = (float(cuts.min()), float(cuts.max()))
    width = max((hi - lo) / n_buckets, 1.0)
    edge = lo + np.floor((cuts - lo) / width) * width
    events = []
    for uid, ss in sessions.items():
        for i, sess in enumerate(ss):
            if sess['track_ids']:
                events.append((float(sess['timestamps'][-1]), uid, i))
    events.sort()
    tables = {w: defaultdict(Counter) for w in windows}
    pop = Counter()
    ptr = 0
    for e in np.unique(edge):
        while ptr < len(events) and events[ptr][0] < e:
            _, uid, i = events[ptr]
            ss = sessions[uid]
            tids = ss[i]['track_ids']
            prev_last = None
            for j in range(i - 1, -1, -1):
                if ss[j]['track_ids']:
                    prev_last = ss[j]['track_ids'][-1]
                    break
            for w in windows:
                _add_session(tables[w], tids, prev_last, w)
            pop.update(tids)
            ptr += 1
        pop_common = [t for t, _ in pop.most_common(2000)]
        for i in np.where(edge == e)[0]:
            yield (int(i), samples[i], tables, pop, pop_common)
