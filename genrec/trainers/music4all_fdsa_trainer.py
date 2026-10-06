import json
import os
import sys
import pickle
from pathlib import Path
import gin
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from genrec.models.fdsa import FDSA
from genrec.modules.utils import parse_config, setup_logger
from genrec.data.music4all_session import Music4AllSASRecDataset, music4all_sasrec_train_collate, music4all_sasrec_eval_collate, build_item_mapping
from genrec.trainers.trainer_utils import setup_accelerator, setup_wandb
from genrec.trainers.music4all_sasrec_trainer import evaluate_session, compute_repeat_explore_metrics

def _build_item_features(item_mapping: dict, num_items: int, feat_path: str, feat_track_ids_path: str, logger) -> torch.Tensor:
    features = torch.load(feat_path, weights_only=True)
    with open(feat_track_ids_path) as f:
        feat_track_ids = json.load(f)
    track_to_row = {tid: i for i, tid in enumerate(feat_track_ids)}
    feat_dim = features.shape[1]
    item_features = torch.zeros(num_items + 1, feat_dim)
    n_missing = 0
    for track_id, item_id in item_mapping.items():
        row = track_to_row.get(track_id)
        if row is None:
            n_missing += 1
            continue
        item_features[item_id] = features[row]
    if n_missing:
        logger.info(f'[fdsa] {n_missing}/{len(item_mapping)} item(s) have no content features - falling back to zero vectors for them.')
    return item_features

@gin.configurable
def train(epochs: int=200, batch_size: int=256, eval_batch_size: int=256, learning_rate: float=0.001, weight_decay: float=0.0, loss_type: str='ce', embed_dim: int=128, num_heads: int=2, num_blocks: int=2, ffn_dim: int=512, dropout: float=0.2, feat_path: str='processed/music4all_features.pt', feat_track_ids_path: str='processed/music4all_track_ids.json', processed_dir: str='processed', l_history: int=20, k_target: int=10, min_sessions: int=50, fast: bool=False, max_users: int=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, top_k: int=10, patience: int=20, eval_every_epoch: int=1, save_dir: str='out/fdsa/music4all/seed42', wandb_logging: bool=False, wandb_project: str='fdsa_music4all', amp: bool=True, mixed_precision_type: str='bf16', seed: int=42) -> None:
    logger = setup_logger(save_dir, name='fdsa_music4all')
    logger.info(f'seed={seed}')
    import random as _random_mod
    import numpy as _np_mod
    torch.manual_seed(seed)
    _np_mod.random.seed(seed)
    _random_mod.seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)
    device = accelerator.device
    if wandb_logging and accelerator.is_main_process:
        setup_wandb(project=wandb_project, config=locals())
    import pickle as _pkl
    sessions_path = Path(processed_dir) / 'user_sessions.pkl'
    with open(sessions_path, 'rb') as f:
        _all_sessions = _pkl.load(f)
    item_mapping = build_item_mapping(_all_sessions, min_sessions=min_sessions, fast=fast)
    _cutoff = n_test_sessions + n_valid_sessions
    history_sets = {}
    for uid, sessions in _all_sessions.items():
        n = len(sessions)
        if n > _cutoff:
            for sess_i in range(n_valid_sessions):
                history_sets[f'{uid}@{sess_i}'] = frozenset((tid for s in sessions[:n - _cutoff + sess_i] for tid in s['track_ids']))
    test_history_sets = {uid: frozenset((tid for s in sessions[:max(0, len(sessions) - n_test_sessions)] for tid in s['track_ids'])) for uid, sessions in _all_sessions.items() if len(sessions) > n_test_sessions}
    split_kwargs = dict(l_history=l_history, k_target=k_target, min_sessions=min_sessions, fast=fast, max_users=max_users, item_mapping=item_mapping, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions, train_step=train_step)
    train_ds = Music4AllSASRecDataset(root=processed_dir, train_test_split='train', **split_kwargs)
    valid_ds = Music4AllSASRecDataset(root=processed_dir, train_test_split='valid', **split_kwargs)
    test_ds = Music4AllSASRecDataset(root=processed_dir, train_test_split='test', **split_kwargs)
    num_items = train_ds.num_items
    max_seq_len = l_history * k_target
    logger.info(f'num_items={num_items}, train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}')
    collate_train = lambda b: music4all_sasrec_train_collate(b, max_seq_len, num_items=num_items if loss_type == 'bce' else 0)
    collate_eval = lambda b: music4all_sasrec_eval_collate(b, max_seq_len)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_train)
    valid_dl = DataLoader(valid_ds, batch_size=eval_batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_eval)
    test_dl = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_eval)
    item_features = _build_item_features(item_mapping, num_items, feat_path, feat_track_ids_path, logger)
    feat_dim = item_features.shape[1]
    model = FDSA(num_items=num_items, max_seq_len=max_seq_len, embed_dim=embed_dim, num_heads=num_heads, num_blocks=num_blocks, ffn_dim=ffn_dim, dropout=dropout, feat_dim=feat_dim, item_features=item_features, loss_type=loss_type)
    model._item_mapping = item_mapping
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_dl, valid_dl, test_dl, model, optimizer = accelerator.prepare(train_dl, valid_dl, test_dl, model, optimizer)
    os.makedirs(save_dir, exist_ok=True)
    best_recall = 0.0
    wait = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_dl, desc=f'Epoch {epoch}', disable=not accelerator.is_main_process)
        for batch in pbar:
            input_ids = batch['input_ids']
            targets = batch['targets']
            negatives = batch.get('negatives', None)
            _, loss = model(input_ids, targets, negatives)
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        avg_loss = epoch_loss / len(train_dl)
        logger.info(f'Epoch {epoch} loss={avg_loss:.4f}')
        if (epoch + 1) % eval_every_epoch != 0:
            continue
        model.eval()
        valid_predictions = evaluate_session(accelerator.unwrap_model(model), valid_dl, device, num_items, top_k, history_sets=history_sets)
        valid_metrics = compute_repeat_explore_metrics(valid_predictions)
        recall = valid_metrics.get(f'Recall@{top_k}', 0.0)
        logger.info(f'Epoch {epoch} Valid: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in valid_metrics.items() if not k.startswith('per_user'))))
        if recall > best_recall:
            best_recall = recall
            wait = 0
            ckpt_path = os.path.join(save_dir, 'best_model.pt')
            torch.save(accelerator.unwrap_model(model).state_dict(), ckpt_path)
            logger.info(f'  New best Recall@{top_k}={best_recall:.4f}, saved to {ckpt_path}')
        else:
            wait += 1
            if wait >= patience:
                logger.info(f'Early stop at epoch {epoch}')
                break
    best_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_path):
        accelerator.unwrap_model(model).load_state_dict(torch.load(best_path, map_location=device))
    test_predictions = evaluate_session(accelerator.unwrap_model(model), test_dl, device, num_items, top_k, history_sets=test_history_sets)
    test_metrics = compute_repeat_explore_metrics(test_predictions)
    logger.info('Test: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in test_metrics.items() if not k.startswith('per_user'))))
    pred_path = os.path.join(save_dir, 'test_predictions.pkl')
    with open(pred_path, 'wb') as f:
        pickle.dump(test_predictions, f)
    logger.info(f'Test predictions saved to {pred_path}')
    metrics_path = os.path.join(save_dir, 'test_metrics.json')
    save_metrics = {k: v for k, v in test_metrics.items() if k != 'per_user'}
    with open(metrics_path, 'w') as f:
        json.dump(save_metrics, f, indent=2)
    logger.info(f'Metrics saved to {metrics_path}')
    if hasattr(accelerator, 'free_memory'):
        accelerator.free_memory()
    del model, optimizer, train_dl, valid_dl, test_dl, accelerator
    import gc as _gc
    _gc.collect()
    import torch as _torch
    if _torch.cuda.is_available():
        _torch.cuda.empty_cache()
        _torch.cuda.synchronize()
if __name__ == '__main__':
    parse_config()
    train()
