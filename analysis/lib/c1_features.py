from typing import Dict, List, Sequence, Tuple
import numpy as np
N_C1 = 256

def pop_c1_vector(codebooks: np.ndarray, track_id_list: Sequence[str], playcounts: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(N_C1, dtype=np.float64)
    for row_idx, tid in enumerate(track_id_list):
        c1 = int(codebooks[row_idx, 0])
        vec[c1] += float(playcounts.get(tid, 0))
    return vec

def _hist_c1_list(history_tids: Sequence[str], sid_index: Dict[str, Sequence[int]]) -> List[int]:
    return [int(sid_index[t][0]) for t in history_tids if t in sid_index]

def history_c1_counts_vector(history_tids: Sequence[str], sid_index: Dict[str, Sequence[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = np.zeros(N_C1, dtype=np.float64)
    for c1 in _hist_c1_list(history_tids, sid_index):
        count[c1] += 1.0
    total = count.sum()
    frac = count / total if total > 0 else count
    present = (count > 0).astype(np.float64)
    return (count, frac, present)

def neighbor_hist_c1(history_tids: Sequence[str], neighbor_table: Dict[str, list], sid_index: Dict[str, Sequence[int]]) -> np.ndarray:
    vec = np.zeros(N_C1, dtype=np.float64)
    for t in history_tids:
        for entry in neighbor_table.get(t, []):
            nb_tid, sim = (entry[0], float(entry[1]))
            sid = sid_index.get(nb_tid)
            if sid is None:
                continue
            vec[int(sid[0])] += max(sim, 0.0)
    s = vec.sum()
    return vec / s if s > 0 else vec

def actr_c1_vector(history_tids: Sequence[str], track_ts: Dict[str, List[float]], sid_index: Dict[str, Sequence[int]], alpha: float=0.5) -> np.ndarray:
    from familiarity.actr_activation import bll_single
    all_ts = [x for t in history_tids for x in track_ts.get(t, [])]
    vec = np.zeros(N_C1, dtype=np.float64)
    if not all_ts:
        return vec
    t_ref = max(all_ts) + 1.0
    for t in set(history_tids):
        sid = sid_index.get(t)
        if sid is None:
            continue
        v = bll_single(track_ts.get(t, []), t_ref=t_ref, alpha=alpha)
        if v != -np.inf:
            vec[int(sid[0])] += float(v)
    return vec

def user_scalars(history_tids: Sequence[str], sid_index: Dict[str, Sequence[int]]) -> Dict[str, float]:
    c1s = _hist_c1_list(history_tids, sid_index)
    n = len(c1s)
    if n == 0:
        return {'u_log_hist_len': 0.0, 'u_unique_ratio': 0.0, 'u_n_unique_c1': 0.0, 'u_c1_entropy': 0.0}
    counts = np.bincount(c1s, minlength=N_C1).astype(np.float64)
    p = counts[counts > 0] / n
    return {'u_log_hist_len': float(np.log1p(n)), 'u_unique_ratio': len(set(history_tids)) / len(history_tids), 'u_n_unique_c1': float((counts > 0).sum()), 'u_c1_entropy': float(-(p * np.log(p)).sum())}

def _rank_desc(vec: np.ndarray) -> np.ndarray:
    order = np.argsort(-vec, kind='stable')
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(vec))
    return ranks.astype(np.float64)
FEATURE_NAMES = ['tiger_c1_prob', 'tiger_c1_logprob', 'tiger_c1_rank', 'tiger_c1_prob_norm', 'pop_c1', 'pop_c1_log', 'pop_c1_rank', 'nbr_hist_c1', 'nbr_hist_c1_rank', 'cf_nbr_hist_c1', 'cf_nbr_hist_c1_rank', 'hist_c1_count', 'hist_c1_frac', 'hist_c1_present', 'actr_c1', 'actr_c1_rank', 'u_log_hist_len', 'u_unique_ratio', 'u_n_unique_c1', 'u_c1_entropy', 'x_tigerprob_histpresent']

def build_feature_matrix(tiger_softmax_row: np.ndarray, pop_vec: np.ndarray, pop_log: np.ndarray, pop_rank: np.ndarray, hist_count: np.ndarray, hist_frac: np.ndarray, hist_present: np.ndarray, nbr_vec: np.ndarray, nbr_rank: np.ndarray, actr_vec: np.ndarray, actr_rank: np.ndarray, u_scalars: Dict[str, float], cf_nbr_vec: np.ndarray=None, cf_nbr_rank: np.ndarray=None) -> np.ndarray:
    p = tiger_softmax_row.astype(np.float64)
    psum = p.sum()
    p_norm = p / psum if psum > 0 else p
    tiger_rank = _rank_desc(p)
    if cf_nbr_vec is None:
        cf_nbr_vec = np.zeros(N_C1)
        cf_nbr_rank = _rank_desc(cf_nbr_vec)
    us = np.array([u_scalars['u_log_hist_len'], u_scalars['u_unique_ratio'], u_scalars['u_n_unique_c1'], u_scalars['u_c1_entropy']], dtype=np.float64)
    cols = [p, np.log(np.clip(p, 1e-12, None)), tiger_rank, p_norm, pop_vec, pop_log, pop_rank, nbr_vec, nbr_rank, cf_nbr_vec, cf_nbr_rank, hist_count, hist_frac, hist_present, actr_vec, actr_rank, np.full(N_C1, us[0]), np.full(N_C1, us[1]), np.full(N_C1, us[2]), np.full(N_C1, us[3]), p * hist_present]
    return np.stack(cols, axis=1)
