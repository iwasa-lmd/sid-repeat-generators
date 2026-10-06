import logging
import math
from typing import Dict, List, Optional
import numpy as np
logger = logging.getLogger(__name__)
K_EVAL = 10

def _hit_at_k(rec_ids: List[Optional[str]], target_ids: List[str], k: int) -> int:
    rec_set = set((r for r in rec_ids[:k] if r is not None))
    return int(bool(rec_set & set(target_ids)))

def _recall_at_k(rec_ids: List[Optional[str]], target_ids: List[str], k: int) -> float:
    if not target_ids:
        return 0.0
    rec_set = set((r for r in rec_ids[:k] if r is not None))
    hits = len(rec_set & set(target_ids))
    return hits / len(target_ids)

def _ndcg_at_k(rec_ids: List[Optional[str]], target_ids: List[str], k: int) -> float:
    if not target_ids:
        return 0.0
    target_set = set(target_ids)
    dcg = 0.0
    for rank, rec_id in enumerate(rec_ids[:k]):
        if rec_id in target_set:
            dcg += 1.0 / math.log2(rank + 2)
    n_rel = min(len(target_ids), k)
    idcg = sum((1.0 / math.log2(r + 2) for r in range(n_rel)))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_user(rec_ids: List[Optional[str]], target_ids: List[str], is_repeat_flags: List[bool], k: int=K_EVAL, user_history_set=None) -> dict:
    rep_ids = [tid for tid, flag in zip(target_ids, is_repeat_flags) if flag]
    exp_ids = [tid for tid, flag in zip(target_ids, is_repeat_flags) if not flag]
    valid_rec = [r for r in rec_ids[:k] if r is not None]
    target_set = set(target_ids)
    rep_set = set(rep_ids)
    if user_history_set is not None:
        rec_repeat_count = sum((1 for r in valid_rec if r in user_history_set))
    else:
        rec_repeat_count = sum((1 for r in valid_rec if r in rep_set))
    rec_rep_ratio = rec_repeat_count / len(valid_rec) if valid_rec else 0.0
    true_rep_ratio = len(rep_ids) / len(target_ids) if target_ids else 0.0
    return {'recall': _recall_at_k(rec_ids, target_ids, k), 'ndcg': _ndcg_at_k(rec_ids, target_ids, k), 'recall_rep': _recall_at_k(rec_ids, rep_ids, k), 'ndcg_rep': _ndcg_at_k(rec_ids, rep_ids, k), 'recall_exp': _recall_at_k(rec_ids, exp_ids, k), 'ndcg_exp': _ndcg_at_k(rec_ids, exp_ids, k), 'rep_ratio_pred': rec_rep_ratio, 'rep_ratio_truth': true_rep_ratio, 'rep_bias': rec_rep_ratio - true_rep_ratio, 'has_repeat_target': len(rep_ids) > 0, 'has_explore_target': len(exp_ids) > 0}

def evaluate_all(predictions: Dict[int, dict], k: int=K_EVAL, sid_type: str='content') -> dict:
    per_user = []
    for uid, pred in predictions.items():
        m = evaluate_user(rec_ids=pred['rec_track_ids'], target_ids=pred['target_track_ids'], is_repeat_flags=pred['is_repeat_flags'], k=k, user_history_set=pred.get('user_history_set'))
        m['user_id'] = uid
        per_user.append(m)
    if not per_user:
        logger.warning('No predictions to evaluate!')
        return {}

    def mean(key, filter_key=None):
        vals = [m[key] for m in per_user if filter_key is None or m.get(filter_key, False)]
        return float(np.mean(vals)) if vals else float('nan')
    result = {'sid_type': sid_type, f'Recall@{k}': mean('recall'), f'NDCG@{k}': mean('ndcg'), f'Recall^Rep@{k}': mean('recall_rep', 'has_repeat_target'), f'NDCG^Rep@{k}': mean('ndcg_rep', 'has_repeat_target'), f'Recall^Exp@{k}': mean('recall_exp', 'has_explore_target'), f'NDCG^Exp@{k}': mean('ndcg_exp', 'has_explore_target'), 'RepRatio_pred': mean('rep_ratio_pred'), 'RepRatio_truth': mean('rep_ratio_truth'), 'RepBias': mean('rep_bias'), 'n_users': len(per_user), 'n_users_rep': sum((m['has_repeat_target'] for m in per_user)), 'n_users_exp': sum((m['has_explore_target'] for m in per_user))}
    result['per_user'] = per_user
    return result

def print_summary(metrics: dict, label: str='') -> None:
    k = K_EVAL
    header = f'=== Repeat/Explore Evaluation ({label}) ==='
    print(header)
    print(f"  Users:        {metrics.get('n_users', '?')}")
    print(f"  Recall@{k}:     {metrics.get(f'Recall@{k}', float('nan')):.4f}")
    print(f"  NDCG@{k}:       {metrics.get(f'NDCG@{k}', float('nan')):.4f}")
    print(f"  Recall^Rep@{k}: {metrics.get(f'Recall^Rep@{k}', float('nan')):.4f}  (n={metrics.get('n_users_rep', '?')})")
    print(f"  NDCG^Rep@{k}:   {metrics.get(f'NDCG^Rep@{k}', float('nan')):.4f}")
    print(f"  Recall^Exp@{k}: {metrics.get(f'Recall^Exp@{k}', float('nan')):.4f}  (n={metrics.get('n_users_exp', '?')})")
    print(f"  NDCG^Exp@{k}:   {metrics.get(f'NDCG^Exp@{k}', float('nan')):.4f}")
    print(f"  RepRatio_pred:  {metrics.get('RepRatio_pred', float('nan')):.4f}")
    print(f"  RepRatio_truth: {metrics.get('RepRatio_truth', float('nan')):.4f}")
    print(f"  RepBias:        {metrics.get('RepBias', float('nan')):.4f}")
