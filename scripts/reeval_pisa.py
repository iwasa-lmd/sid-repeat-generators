import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
from genrec.data.music4all_tiger import history_track_id_set

def load_eval_module():
    eval_path = ROOT / 'eval' / 'repeat_explore_eval.py'
    spec = importlib.util.spec_from_file_location('repeat_explore_eval', eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def recompute_predictions(predictions: dict, all_sessions: dict, n_test_sessions: int, n_valid_sessions: int, align_index=None, k_target: int=10) -> dict:
    cutoff = n_test_sessions + n_valid_sessions
    new_predictions = {}
    for uid_str, pred in predictions.items():
        uid_str = str(uid_str)
        parts = uid_str.split('@')
        base_uid = int(parts[0])
        sess_i = int(parts[1]) if len(parts) > 1 else 0
        if base_uid not in all_sessions:
            new_predictions[uid_str] = pred
            continue
        sessions = all_sessions[base_uid]
        n = len(sessions)
        target_idx = n - n_test_sessions + sess_i
        if target_idx < 0 or target_idx >= n:
            new_predictions[uid_str] = pred
            continue
        full_history_set = history_track_id_set(sessions, target_idx)
        target_track_ids = pred['target_track_ids']
        if align_index is not None:
            target_track_ids = [t for t in sessions[target_idx]['track_ids'] if t in align_index][:k_target]
            if not target_track_ids:
                continue
            pred = {**pred, 'target_track_ids': target_track_ids}
        new_is_repeat_flags = [tid in full_history_set for tid in target_track_ids]
        new_predictions[uid_str] = {**pred, 'is_repeat_flags': new_is_repeat_flags, 'user_history_set': full_history_set}
    return new_predictions

def reeval_dir(model_dir: str, all_sessions: dict, n_test_sessions: int, n_valid_sessions: int, eval_mod, overwrite: bool=False, align_index=None) -> None:
    pred_path = Path(model_dir) / 'test_predictions.pkl'
    if not pred_path.exists():
        print(f'  [SKIP] {pred_path} does not exist')
        return
    out_path = Path(model_dir) / 'test_metrics_pisa.json'
    if out_path.exists() and (not overwrite):
        print(f'  [SKIP] {out_path} exists (use --overwrite to replace)')
        return
    print(f'  Loading {pred_path} ...')
    with open(pred_path, 'rb') as f:
        predictions = pickle.load(f)
    print(f'  {len(predictions)} samples loaded')
    print('  Recomputing is_repeat_flags & user_history_set (full history) ...')
    new_predictions = recompute_predictions(predictions, all_sessions, n_test_sessions, n_valid_sessions, align_index=align_index)
    print('  Computing metrics ...')
    metrics = eval_mod.evaluate_all(new_predictions, sid_type='item_id')
    save_metrics = {k: v for k, v in metrics.items() if k != 'per_user'}
    with open(out_path, 'w') as f:
        json.dump(save_metrics, f, indent=2)
    print(f'  Saved → {out_path}')
    k = eval_mod.K_EVAL
    print(f"  Recall@{k}={save_metrics.get(f'Recall@{k}', float('nan')):.4f}  NDCG@{k}={save_metrics.get(f'NDCG@{k}', float('nan')):.4f}  RepRatio_pred={save_metrics.get('RepRatio_pred', float('nan')):.4f}  RepRatio_truth={save_metrics.get('RepRatio_truth', float('nan')):.4f}  RepBias={save_metrics.get('RepBias', float('nan')):.4f}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run_dirs', nargs='+', required=True)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--n_test_sessions', type=int, default=10)
    p.add_argument('--n_valid_sessions', type=int, default=5)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--align_index', default=None)
    return p.parse_args()

def _abs(path: str) -> str:
    p = Path(path)
    return str(p) if p.is_absolute() else str(ROOT / p)

def main():
    args = parse_args()
    sessions_path = ROOT / args.processed_dir / 'user_sessions.pkl'
    print(f'Loading user_sessions from {sessions_path} ...')
    with open(sessions_path, 'rb') as f:
        all_sessions = pickle.load(f)
    print(f'  {len(all_sessions)} users loaded')
    eval_mod = load_eval_module()
    align_index = None
    if args.align_index:
        with open(_abs(args.align_index)) as f:
            align_index = set(json.load(f))
    targets = [(d, d) for d in args.run_dirs]
    for label, model_dir in targets:
        print(f'\n=== {label} ===')
        reeval_dir(_abs(model_dir), all_sessions, args.n_test_sessions, args.n_valid_sessions, eval_mod, overwrite=args.overwrite, align_index=align_index)
    print('\nDone.')
if __name__ == '__main__':
    main()
