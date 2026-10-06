import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.decode.trie_constrained import build_global_sid_trie
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, generate_lists, load_model, load_test_dataset, merge_quota
from familiarity.actr_activation import bll_single
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
TOP_K = 10
FEATURE_NAMES = ['actr_top5_sum', 'unique_ratio', 'log_history_size']

def load_valid_dataset(processed_dir: str, fast: bool=False) -> Music4AllTIGERDataset:
    return Music4AllTIGERDataset(root=processed_dir, sid_type='content', train_test_split='valid', l_history=20, k_target=10, min_sessions=50, fast=fast, n_test_sessions=10, n_valid_sessions=5, train_step=5)

def _sample_feature(sample: dict, user_track_timestamps: dict) -> np.ndarray:
    history_tids = sample.get('history_track_ids', [])
    if not history_tids:
        return np.array([-10.0, 0.0, 0.0])
    base_uid = int(str(sample['user_id']).split('@')[0])
    track_ts = user_track_timestamps.get(base_uid, {})
    all_known_ts = [t for tid in history_tids for t in track_ts.get(tid, [])]
    if all_known_ts:
        t_ref = max(all_known_ts) + 1.0
        acts = []
        for tid in set(history_tids):
            v = bll_single(track_ts.get(tid, []), t_ref=t_ref, alpha=0.5)
            if v != -np.inf:
                acts.append(v)
        acts.sort(reverse=True)
        actr_top5 = float(sum(acts[:5])) if acts else -10.0
    else:
        actr_top5 = -10.0
    unique_ratio = len(set(history_tids)) / len(history_tids)
    log_history_size = float(np.log1p(len(sample.get('user_history_set', []))))
    return np.array([actr_top5, unique_ratio, log_history_size])

def compute_features(samples: List[dict], user_track_timestamps: dict) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    X, y = ([], [])
    session_features: Dict[str, np.ndarray] = {}
    for s in samples:
        feat = _sample_feature(s, user_track_timestamps)
        session_features[str(s['user_id'])] = feat
        for flag in s['is_repeat_flags']:
            X.append(feat)
            y.append(1 if flag else 0)
    return (np.array(X), np.array(y), session_features)

def fit_repeat_probability_model(valid_ds: Music4AllTIGERDataset, user_track_timestamps: dict):
    from sklearn.linear_model import LogisticRegression
    X, y, _ = compute_features(valid_ds.samples, user_track_timestamps)
    logger.info(f'S3 fit: {len(y)} targets, {y.mean():.4f} repeat rate, feature means={X.mean(axis=0)}')
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    logger.info(f'S3 fit coefficients: {dict(zip(FEATURE_NAMES, clf.coef_[0]))}, intercept={clf.intercept_[0]:.4f}')
    return clf

def compute_personalized_k_rep(clf, test_ds: Music4AllTIGERDataset, user_track_timestamps: dict, top_k: int=TOP_K, k_rep_scale: float=1.0) -> Dict[str, int]:
    _, _, session_features = compute_features(test_ds.samples, user_track_timestamps)
    k_rep_by_uid = {}
    uids = list(session_features.keys())
    feats = np.array([session_features[u] for u in uids])
    p_hat = clf.predict_proba(feats)[:, 1]
    for uid, p in zip(uids, p_hat):
        k_rep_by_uid[uid] = int(min(top_k, max(0, round(top_k * p * k_rep_scale))))
    return (k_rep_by_uid, dict(zip(uids, p_hat.tolist())))

def evaluate_personalized(repeat_lists: Dict[str, List[Optional[str]]], explore_lists: Dict[str, List[str]], metas: Dict[str, dict], k_rep_by_uid: Dict[str, int]) -> dict:
    predictions = {}
    for uid, meta in metas.items():
        k_rep = k_rep_by_uid.get(uid, 0)
        merged = merge_quota(repeat_lists[uid], explore_lists[uid], k_rep)
        predictions[uid] = {'rec_track_ids': merged, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags'], 'user_history_set': meta['user_history_set']}
    metrics = compute_repeat_explore_metrics(predictions)
    return {k: v for k, v in metrics.items() if not str(k).startswith('per_user')}

def evaluate_fixed(repeat_lists: Dict[str, List[Optional[str]]], explore_lists: Dict[str, List[str]], metas: Dict[str, dict], k_rep: int) -> dict:
    predictions = {}
    for uid, meta in metas.items():
        merged = merge_quota(repeat_lists[uid], explore_lists[uid], k_rep)
        predictions[uid] = {'rec_track_ids': merged, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags'], 'user_history_set': meta['user_history_set']}
    metrics = compute_repeat_explore_metrics(predictions)
    return {k: v for k, v in metrics.items() if not str(k).startswith('per_user')}

def per_user_repbias_distribution(repeat_lists, explore_lists, metas, k_rep_spec) -> dict:
    biases = []
    for uid, meta in metas.items():
        k_rep = k_rep_spec if isinstance(k_rep_spec, int) else k_rep_spec.get(uid, 0)
        merged = merge_quota(repeat_lists[uid], explore_lists[uid], k_rep)
        valid_rec = [r for r in merged[:TOP_K] if r is not None]
        if not valid_rec:
            continue
        pred_rep_ratio = sum((1 for r in valid_rec if r in meta['user_history_set'])) / len(valid_rec)
        target_ids = meta['target_track_ids']
        flags = meta['is_repeat_flags']
        true_rep_ratio = sum(flags) / len(flags) if flags else 0.0
        biases.append(pred_rep_ratio - true_rep_ratio)
    arr = np.array(biases)
    return {'mean_abs_repbias': float(np.mean(np.abs(arr))), 'median_abs_repbias': float(np.median(np.abs(arr))), 'p90_abs_repbias': float(np.percentile(np.abs(arr), 90)), 'n_users': len(arr)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--explore_checkpoint', required=True)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--beam_repeat', type=int, default=20)
    p.add_argument('--beam_explore', type=int, default=20)
    p.add_argument('--fixed_k_rep', type=int, default=3)
    p.add_argument('--k_rep_scale', type=float, default=1.0)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--out_dir', default='results/staged_mitigation_s3')
    p.add_argument('--cache_path', default=None)
    p.add_argument('--fast', action='store_true')
    args = p.parse_args()
    cache_path = Path(args.cache_path) if args.cache_path else ROOT / args.out_dir / 'lists_cache.pkl'
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(ROOT / args.processed_dir / 'user_track_timestamps.pkl', 'rb') as f:
        user_track_timestamps = pickle.load(f)
    valid_ds = load_valid_dataset(str(ROOT / args.processed_dir), fast=args.fast)
    test_ds = load_test_dataset(str(ROOT / args.processed_dir), fast=args.fast)
    logger.info(f'Valid samples: {len(valid_ds.samples)}, Test samples: {len(test_ds.samples)}')
    clf = fit_repeat_probability_model(valid_ds, user_track_timestamps)
    k_rep_by_uid, p_hat_by_uid = compute_personalized_k_rep(clf, test_ds, user_track_timestamps, k_rep_scale=args.k_rep_scale)
    k_reps = np.array(list(k_rep_by_uid.values()))
    logger.info(f'Personalized k_rep distribution (scale={args.k_rep_scale}): mean={k_reps.mean():.2f}, std={k_reps.std():.2f}, hist={np.bincount(k_reps, minlength=11).tolist()}')
    if cache_path.exists():
        logger.info(f'Loading cached repeat/explore lists from {cache_path}')
        with open(cache_path, 'rb') as f:
            repeat_lists, explore_lists, metas, timing = pickle.load(f)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = load_model(str(ROOT / args.checkpoint), device)
        explore_model = load_model(str(ROOT / args.explore_checkpoint), device)
        prefix_to_next, sid_to_track_ids_map = build_global_sid_trie(test_ds.codebooks, test_ds.track_id_list, sem_id_dim=SEM_ID_DIM)
        repeat_lists, explore_lists, metas, timing = generate_lists(model, test_ds, prefix_to_next, sid_to_track_ids_map, beam_repeat=args.beam_repeat, beam_explore=args.beam_explore, device=device, batch_size=args.batch_size, explore_model=explore_model)
        logger.info(f'Generation done: {timing}')
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump((repeat_lists, explore_lists, metas, timing), f)
        logger.info(f'Cached lists -> {cache_path}')
    fixed_metrics = evaluate_fixed(repeat_lists, explore_lists, metas, args.fixed_k_rep)
    personalized_metrics = evaluate_personalized(repeat_lists, explore_lists, metas, k_rep_by_uid)
    logger.info(f"S3-a fixed(k_rep={args.fixed_k_rep}): Recall@10={fixed_metrics['Recall@10']:.4f} Recall^Exp@10={fixed_metrics['Recall^Exp@10']:.4f} RepBias={fixed_metrics['RepBias']:.4f}")
    logger.info(f"S3-a personalized: Recall@10={personalized_metrics['Recall@10']:.4f} Recall^Exp@10={personalized_metrics['Recall^Exp@10']:.4f} RepBias={personalized_metrics['RepBias']:.4f}")
    dist_fixed = per_user_repbias_distribution(repeat_lists, explore_lists, metas, args.fixed_k_rep)
    dist_personalized = per_user_repbias_distribution(repeat_lists, explore_lists, metas, k_rep_by_uid)
    logger.info(f'S3-b |RepBias|_u distribution fixed:        {dist_fixed}')
    logger.info(f'S3-b |RepBias|_u distribution personalized: {dist_personalized}')
    result = {'fixed_k_rep': args.fixed_k_rep, 'fixed_metrics': fixed_metrics, 'personalized_metrics': personalized_metrics, 'k_rep_distribution': np.bincount(k_reps, minlength=11).tolist(), 'dist_fixed': dist_fixed, 'dist_personalized': dist_personalized, 'logreg_coef': dict(zip(FEATURE_NAMES, clf.coef_[0].tolist())), 'logreg_intercept': float(clf.intercept_[0]), 'timing': timing}
    out_path = out_dir / f's3_results_scale{args.k_rep_scale}.json'
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f'Saved -> {out_path}')
if __name__ == '__main__':
    main()
