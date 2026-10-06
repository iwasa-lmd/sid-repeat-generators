import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional
import gin
import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from genrec.models.diger import Diger
from genrec.modules.utils import setup_logger
from genrec.data.music4all_diger import Music4AllDIGERDataset
from genrec.data.music4all_tiger import history_track_id_set
from genrec.trainers.music4all_diger_collate import diger_train_collate, diger_eval_collate
from genrec.decode.catalog_trie import TrieProcessor, catalog_item_ids
from genrec.trainers.music4all_tiger_trainer import build_sid_to_track_id_map, sids_to_track_ids
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics

def evaluate_session_diger(model: Diger, dataset: Music4AllDIGERDataset, device: torch.device, content_features: torch.Tensor, max_history_items: int, beam_size: int=30, eval_batch_size: int=64, history_sets: Optional[dict]=None, amp_dtype: torch.dtype=torch.bfloat16, catalog: Optional[set]=None) -> dict:
    model.eval()
    use_amp = device.type == 'cuda'
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        catalog_sem_ids = model.encode_catalog_sids(content_features.to(device)).cpu().numpy()
    sid_to_track_id = build_sid_to_track_id_map(catalog_sem_ids, dataset.track_id_list)
    logit_processor = None
    if catalog is not None:
        allowed = {tuple((int(c) for c in catalog_sem_ids[i])) for i, t in enumerate(dataset.track_id_list) if t in catalog}
        logit_processor = TrieProcessor(allowed, device)
    predictions = {}
    collate_fn = lambda b: diger_eval_collate(b, dataset.track_to_row, content_features, max_history_items)
    eval_loader = DataLoader(list(range(len(dataset.samples))), batch_size=eval_batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([dataset.samples[i] for i in idxs]))
    sem_id_dim = model.sem_id_dim
    codebook_size = model.codebook_size
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        for batch in tqdm(eval_loader, desc='DIGER eval'):
            unique_content = batch['unique_content'].to(device)
            history_idx = batch['history_idx'].to(device)
            history_mask = batch['history_mask'].to(device)
            B_cur = history_idx.size(0)
            preds = model.generate(unique_content, history_idx, history_mask, num_beams=beam_size, logit_processor=logit_processor)
            preds = preds[:, 1:]
            preds = preds.reshape(B_cur, beam_size, sem_id_dim).cpu()
            for i, meta in enumerate(batch['meta']):
                uid = meta['user_id']
                rec_track_ids = sids_to_track_ids(preds[i], catalog_sem_ids, dataset.track_id_list, codebook_size, sem_id_dim, sid_to_track_id=sid_to_track_id)
                entry = {'rec_track_ids': rec_track_ids, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags']}
                if history_sets is not None:
                    uid_str = str(uid)
                    if uid_str in history_sets:
                        entry['user_history_set'] = history_sets[uid_str]
                predictions[uid] = entry
    return predictions

@gin.configurable
def train(epochs: int=200, batch_size: int=256, infer_batch_size: int=64, learning_rate: float=0.0001, weight_decay: float=0.0, rqvae_lr: float=1e-05, lr_sigma: float=0.001, processed_dir: str='processed', content_features_path: str='processed/music4all_features.pt', content_track_ids_path: str='processed/music4all_track_ids.json', rqvae_pretrained_path: str='processed/rqvae_content/rqvae_diger_pretrain.pt', l_history: int=20, k_target: int=10, min_sessions: int=50, fast: bool=False, max_users: int=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, num_layers: int=4, num_decoder_layers: int=4, d_model: int=128, d_ff: int=1024, num_heads: int=6, d_kv: int=64, dropout_rate: float=0.1, feed_forward_proj: str='relu', codebook_size: int=256, sem_id_dim: int=4, content_dim: int=512, embed_dim: int=32, content_hidden_dims: List[int]=[256, 128, 64, 32], commitment_weight: float=0.25, ud_mode: str='frqud', gumbel_temperature: float=2.0, initial_std: float=2.0, sigma_lambda: float=1.7, hot_threshold_ratio: float=1.5, usage_momentum: float=0.99, fixed_gumbel_noise_scale: float=1.0, beam_size: int=30, early_stop_patience: int=10, eval_valid_every_n_epochs: int=1, save_dir: str='out/diger/music4all/seed42', seed: int=42, num_workers: int=4, resume: bool=True, amp_dtype: str='bfloat16', catalog_constrained: bool=True) -> None:
    logger = setup_logger(save_dir, name='diger')
    logger.info(f'seed={seed}, ud_mode={ud_mode}, amp_dtype={amp_dtype}')
    _amp_dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}[amp_dtype]
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random as _random_mod
    _random_mod.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')
    max_history_items = l_history * k_target
    use_adaptive_selection = ud_mode in ('frqud', 'both')
    use_learnable_sigma = ud_mode in ('sdud', 'both')
    model_config = {'sem_id_dim': sem_id_dim, 'codebook_size': codebook_size, 'content_dim': content_dim, 'embed_dim': embed_dim, 'content_hidden_dims': content_hidden_dims, 'commitment_weight': commitment_weight, 'num_layers': num_layers, 'num_decoder_layers': num_decoder_layers, 'd_model': d_model, 'd_ff': d_ff, 'num_heads': num_heads, 'd_kv': d_kv, 'dropout_rate': dropout_rate, 'feed_forward_proj': feed_forward_proj, 'pad_token_id': 0, 'eos_token_id': 0, 'use_adaptive_selection': use_adaptive_selection, 'hot_threshold_ratio': hot_threshold_ratio, 'usage_momentum': usage_momentum, 'fixed_gumbel_noise_scale': fixed_gumbel_noise_scale, 'use_learnable_sigma': use_learnable_sigma, 'initial_std': initial_std, 'sigma_lambda': sigma_lambda}
    content_features = torch.load(content_features_path, weights_only=True).float()
    split_kwargs = dict(l_history=l_history, k_target=k_target, min_sessions=min_sessions, fast=fast, max_users=max_users, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions, train_step=train_step, content_features_path=content_features_path, content_track_ids_path=content_track_ids_path)

    def _make_ds(split):
        return Music4AllDIGERDataset(root=processed_dir, train_test_split=split, **split_kwargs)
    train_ds = _make_ds('train')
    valid_ds = _make_ds('valid')
    test_ds = _make_ds('test')
    catalog = catalog_item_ids(processed_dir, min_sessions) if catalog_constrained else None
    _cutoff = n_test_sessions + n_valid_sessions
    history_sets, test_history_sets = ({}, {})
    for uid, sessions in train_ds._user_sessions.items():
        n = len(sessions)
        if n > _cutoff:
            for sess_i in range(n_valid_sessions):
                target_idx = n - _cutoff + sess_i
                history_sets[f'{uid}@{sess_i}'] = history_track_id_set(sessions, target_idx)
        if n > n_test_sessions:
            for sess_i in range(n_test_sessions):
                target_idx = n - n_test_sessions + sess_i
                test_history_sets[f'{uid}@{sess_i}'] = history_track_id_set(sessions, target_idx)
    collate_train = lambda b: diger_train_collate(b, train_ds.track_to_row, content_features, max_history_items)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False, drop_last=True, collate_fn=collate_train)
    logger.info(f'Train: {len(train_loader)} batches, Valid: {len(valid_ds)} samples, Test: {len(test_ds)} samples')
    os.makedirs(save_dir, exist_ok=True)
    latest_ckpt_path = os.path.join(save_dir, 'latest_checkpoint.pt')
    model = Diger(model_config).to(device)
    start_epoch = 0
    best_valid_recall10 = 0.0
    early_stop_counter = 0
    resumed = False
    ckpt = None
    if resume and os.path.exists(latest_ckpt_path):
        logger.info(f'Resuming from checkpoint: {latest_ckpt_path}')
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        for layer in model.rqvae.layers:
            layer.kmeans_initted = True
        start_epoch = ckpt['epoch'] + 1
        best_valid_recall10 = ckpt['best_valid_recall10']
        early_stop_counter = ckpt['early_stop_counter']
        torch.set_rng_state(ckpt['torch_rng_state'].cpu())
        if torch.cuda.is_available() and ckpt.get('cuda_rng_state') is not None:
            try:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng_state']])
            except RuntimeError as e:
                logger.warning(f'  Failed to restore cuda_rng_state, skipping: {e}')
        np.random.set_state(ckpt['numpy_rng_state'])
        _random_mod.setstate(ckpt['python_rng_state'])
        resumed = True
        logger.info(f'  resumed at epoch={start_epoch}, best_valid_recall10={best_valid_recall10:.4f}, early_stop_counter={early_stop_counter}')
    elif rqvae_pretrained_path and os.path.exists(rqvae_pretrained_path):
        model.load_rqvae_pretrained(rqvae_pretrained_path)
        logger.info(f'RQ-VAE warm-start: {rqvae_pretrained_path}')
    else:
        logger.warning(f'RQ-VAE pretrained checkpoint not found ({rqvae_pretrained_path}), training from scratch')
    model.model.gradient_checkpointing_enable()
    total_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    rqvae_params = sum((p.numel() for p in model.rqvae.parameters() if p.requires_grad))
    logger.info(f'Params: {total_params:,} (rqvae: {rqvae_params:,})')
    param_groups = [{'params': model.model.parameters(), 'lr': learning_rate}, {'params': list(model.rqvae.parameters()) + list(model.sid_bridge.parameters()), 'lr': rqvae_lr}]
    if model.sdud is not None:
        param_groups.append({'params': model.sdud.parameters(), 'lr': lr_sigma})
    optimizer = Adam(param_groups, weight_decay=weight_decay)
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if resumed:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        del ckpt
    if start_epoch >= epochs:
        logger.info(f'start_epoch={start_epoch} >= epochs={epochs}; skipping training and running the final test evaluation only')
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss, total_gen_raw, total_vq, total_recon = (0.0, 0.0, 0.0, 0.0)
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            unique_content = batch['unique_content'].to(device)
            history_idx = batch['history_idx'].to(device)
            history_mask = batch['history_mask'].to(device)
            target_idx = batch['target_idx'].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', dtype=_amp_dtype, enabled=use_amp):
                out = model(unique_content, history_idx, history_mask, target_idx, gumbel_t=gumbel_temperature)
                total_loss_step = out.loss_gen + out.quantize_loss.mean() + out.recon_loss.mean()
            scaler.scale(total_loss_step).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += total_loss_step.item()
            total_gen_raw += out.loss_gen_raw.item()
            total_vq += out.quantize_loss.mean().item()
            total_recon += out.recon_loss.mean().item()
        n_batches = len(train_loader)
        sigma_str = f' sigma={out.sigma.item():.4f}' if out.sigma is not None else ''
        logger.info(f'Epoch {epoch} loss={total_loss / n_batches:.4f} gen={total_gen_raw / n_batches:.4f} vq={total_vq / n_batches:.4f} recon={total_recon / n_batches:.4f}{sigma_str}')
        should_eval = (epoch + 1) % eval_valid_every_n_epochs == 0
        stop_now = False
        if should_eval:
            valid_predictions = evaluate_session_diger(model, valid_ds, device, content_features, max_history_items, beam_size=beam_size, eval_batch_size=infer_batch_size, history_sets=history_sets, amp_dtype=_amp_dtype, catalog=catalog)
            valid_metrics = compute_repeat_explore_metrics(valid_predictions)
            cur_recall10 = valid_metrics.get('Recall@10', 0.0)
            logger.info(f'Epoch {epoch} Valid: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in valid_metrics.items() if not k.startswith('per_user'))))
            if cur_recall10 > best_valid_recall10:
                best_valid_recall10 = cur_recall10
                early_stop_counter = 0
                torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pt'))
                logger.info(f'  New best Valid Recall@10={cur_recall10:.4f}')
            else:
                early_stop_counter += 1
                logger.info(f'No improvement: {early_stop_counter}/{early_stop_patience}')
            if early_stop_counter >= early_stop_patience:
                stop_now = True
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': scaler.state_dict(), 'best_valid_recall10': best_valid_recall10, 'early_stop_counter': early_stop_counter, 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'numpy_rng_state': np.random.get_state(), 'python_rng_state': _random_mod.getstate()}, latest_ckpt_path)
        if stop_now:
            logger.info(f'Early stop at epoch {epoch}')
            break
    best_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    test_predictions = evaluate_session_diger(model, test_ds, device, content_features, max_history_items, beam_size=beam_size, eval_batch_size=infer_batch_size, history_sets=test_history_sets, amp_dtype=_amp_dtype, catalog=catalog)
    test_metrics = compute_repeat_explore_metrics(test_predictions)
    logger.info('Final Test: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in test_metrics.items() if not k.startswith('per_user'))))
    pred_path = os.path.join(save_dir, 'test_predictions.pkl')
    with open(pred_path, 'wb') as f:
        pickle.dump(test_predictions, f)
    metrics_path = os.path.join(save_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({k: v for k, v in test_metrics.items() if k != 'per_user'}, f, indent=2)
    logger.info(f'Saved predictions -> {pred_path}')
    logger.info(f'Saved metrics     -> {metrics_path}')
    del model, optimizer
    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
