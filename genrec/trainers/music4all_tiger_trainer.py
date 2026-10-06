import json
import os
import sys
import pickle
from pathlib import Path
from typing import Dict, List
import gin
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from genrec.models.tiger import Tiger
from genrec.modules.utils import parse_config, setup_logger
from genrec.data.music4all_tiger import Music4AllTIGERDataset, history_track_id_set
from genrec.data.schemas import SeqData
from genrec.decode.catalog_trie import TrieProcessor, catalog_item_ids
from genrec.trainers.trainer_utils import setup_wandb
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics

def _encode_flat_sids(raw: List[int], codebook_size: int, sem_id_dim: int, max_history_tokens: int) -> tuple:
    offset = [int(code) + j % sem_id_dim * codebook_size + 1 for j, code in enumerate(raw)]
    L = len(offset)
    if L > max_history_tokens:
        offset = offset[-max_history_tokens:]
        L = max_history_tokens
    start = max_history_tokens - L
    return (offset, start)

def tiger_train_collate(batch: List[SeqData], codebook_size: int=256, sem_id_dim: int=4, max_history_tokens: int=800) -> Dict[str, torch.Tensor]:
    B = len(batch)
    input_ids = torch.zeros(B, max_history_tokens, dtype=torch.long)
    attention_mask = torch.zeros(B, max_history_tokens, dtype=torch.long)
    label_list = []
    for i, sample in enumerate(batch):
        raw = sample.item_ids
        offset, start = _encode_flat_sids(raw, codebook_size, sem_id_dim, max_history_tokens)
        input_ids[i, start:] = torch.tensor(offset, dtype=torch.long)
        attention_mask[i, start:] = 1
        tgt = sample.target_ids
        offset_tgt = [int(c) + j % sem_id_dim * codebook_size + 1 for j, c in enumerate(tgt)]
        label_list.append(offset_tgt)
    labels = torch.tensor(label_list, dtype=torch.long)
    raw_targets = torch.tensor([s.target_ids for s in batch], dtype=torch.long)
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels, 'raw_targets': raw_targets}

def tiger_eval_collate(batch_meta: List[dict], codebook_size: int=256, sem_id_dim: int=4, max_history_tokens: int=800) -> Dict:
    B = len(batch_meta)
    input_ids = torch.zeros(B, max_history_tokens, dtype=torch.long)
    attention_mask = torch.zeros(B, max_history_tokens, dtype=torch.long)
    for i, meta in enumerate(batch_meta):
        raw = meta['history_flat']
        offset, start = _encode_flat_sids(raw, codebook_size, sem_id_dim, max_history_tokens)
        input_ids[i, start:] = torch.tensor(offset, dtype=torch.long)
        attention_mask[i, start:] = 1
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'meta': batch_meta}

def build_sid_to_track_id_map(codebooks: np.ndarray, track_id_list: List[str]) -> Dict[tuple, str]:
    sid_map: Dict[tuple, str] = {}
    for row, tid in zip(codebooks, track_id_list):
        key = tuple((int(x) for x in row))
        if key not in sid_map:
            sid_map[key] = tid
    return sid_map

def sids_to_track_ids(pred_sids: torch.Tensor, codebooks: np.ndarray, track_id_list: List[str], codebook_size: int, sem_id_dim: int, sid_to_track_id: Dict[tuple, str]=None) -> List[str]:
    if sid_to_track_id is None:
        sid_to_track_id = build_sid_to_track_id_map(codebooks, track_id_list)
    raw = np.zeros((len(pred_sids), sem_id_dim), dtype=np.int64)
    for j in range(sem_id_dim):
        raw[:, j] = pred_sids[:, j].cpu().numpy() - j * codebook_size - 1
    track_ids = []
    seen = set()
    for sid in raw:
        sid_tuple = tuple(sid.tolist())
        if sid_tuple in seen:
            continue
        seen.add(sid_tuple)
        track_ids.append(sid_to_track_id.get(sid_tuple))
        if len(track_ids) >= 10:
            break
    return track_ids

def evaluate_session_tiger(model: Tiger, dataset: Music4AllTIGERDataset, device: torch.device, codebook_size: int, sem_id_dim: int, max_history_tokens: int, beam_size: int=30, eval_batch_size: int=64, history_sets: dict=None, amp_dtype: torch.dtype=torch.bfloat16, logit_processor=None) -> dict:
    model.eval()
    predictions = {}
    sid_to_track_id = build_sid_to_track_id_map(dataset.codebooks, dataset.track_id_list)
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(list(range(len(dataset.samples))), batch_size=eval_batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([dataset.samples[i] for i in idxs]))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc='TIGER eval'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B_cur = input_ids.size(0)
            preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=beam_size, logit_processor=logit_processor)
            preds = preds[:, 1:]
            preds = preds.reshape(B_cur, beam_size, sem_id_dim).cpu()
            for i, meta in enumerate(batch['meta']):
                uid = meta['user_id']
                rec_track_ids = sids_to_track_ids(preds[i], dataset.codebooks, dataset.track_id_list, codebook_size, sem_id_dim, sid_to_track_id=sid_to_track_id)
                entry = {'rec_track_ids': rec_track_ids, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags']}
                if history_sets is not None:
                    uid_str = str(uid)
                    if uid_str in history_sets:
                        entry['user_history_set'] = history_sets[uid_str]
                predictions[uid] = entry
    return predictions

def calculate_pos_index(preds, labels, maxk=20):
    labels_expanded = labels.unsqueeze(1).expand_as(preds)
    match = (preds == labels_expanded).all(dim=-1)
    first = match.int().cumsum(dim=1) == 1
    return match & first

@gin.configurable
def train(epochs: int=200, batch_size: int=256, infer_batch_size: int=64, learning_rate: float=0.0001, weight_decay: float=0.0, processed_dir: str='processed', sid_type: str='content', l_history: int=20, k_target: int=10, min_sessions: int=50, fast: bool=False, max_users: int=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, num_layers: int=4, num_decoder_layers: int=4, d_model: int=128, d_ff: int=1024, num_heads: int=6, d_kv: int=64, dropout_rate: float=0.1, feed_forward_proj: str='relu', codebook_size: int=256, sem_id_dim: int=4, lr_schedule: str='none', num_warmup_steps: int=0, temperature: float=1.0, beam_size: int=30, early_stop_patience: int=3, eval_valid_every_n_epochs: int=1, eval_test_every_epoch: int=2, save_dir: str='out/tiger/music4all/content', wandb_logging: bool=False, wandb_project: str='tiger_music4all', seed: int=42, resume: bool=True, amp_dtype: str='bfloat16', catalog_constrained: bool=True) -> None:
    logger = setup_logger(save_dir, name=f'tiger_{sid_type}')
    logger.info(f'seed={seed}, amp_dtype={amp_dtype}')
    _amp_dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}[amp_dtype]
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random as _random_mod
    _random_mod.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}, sid_type: {sid_type}')
    vocab_size = codebook_size * sem_id_dim + 1
    max_history_tokens = l_history * k_target * sem_id_dim
    model_config = {'num_layers': num_layers, 'num_decoder_layers': num_decoder_layers, 'd_model': d_model, 'd_ff': d_ff, 'num_heads': num_heads, 'd_kv': d_kv, 'dropout_rate': dropout_rate, 'vocab_size': vocab_size, 'pad_token_id': 0, 'eos_token_id': 0, 'feed_forward_proj': feed_forward_proj, 'sem_id_dim': sem_id_dim}
    if wandb_logging:
        setup_wandb(project=wandb_project, config={**model_config, 'sid_type': sid_type})
    split_kwargs = dict(l_history=l_history, k_target=k_target, min_sessions=min_sessions, fast=fast, max_users=max_users, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions, train_step=train_step)

    def _make_ds(split):
        return Music4AllTIGERDataset(root=processed_dir, sid_type=sid_type, train_test_split=split, **split_kwargs)
    train_ds = _make_ds('train')
    valid_ds = _make_ds('valid')
    test_ds = _make_ds('test')
    logit_processor = None
    if catalog_constrained:
        catalog = catalog_item_ids(processed_dir, min_sessions)
        allowed = {tuple((int(c) for c in train_ds.sid_index[t])) for t in train_ds.sid_index if t in catalog}
        logit_processor = TrieProcessor(allowed, device)
        logger.info(f'Catalog-constrained decoding: {len(allowed)} Semantic IDs from {sum((t in catalog for t in train_ds.sid_index))} of {len(train_ds.sid_index)} items')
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
    collate_train = lambda b: tiger_train_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, collate_fn=collate_train)
    logger.info(f'Train: {len(train_loader)} batches, Valid: {len(valid_ds)} samples, Test: {len(test_ds)} samples')
    model = Tiger(model_config).to(device)
    model.model.gradient_checkpointing_enable()
    total_params, emb_params = model.num_parameters
    logger.info(f'Params: {total_params:,} (emb: {emb_params:,})')
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = None
    if lr_schedule == 'cosine' and epochs > 0:
        total_steps = len(train_loader) * epochs
        if num_warmup_steps > 0:
            warmup_sch = LinearLR(optimizer, start_factor=0.01, total_iters=num_warmup_steps)
            cosine_sch = CosineAnnealingLR(optimizer, T_max=total_steps - num_warmup_steps)
            scheduler = SequentialLR(optimizer, [warmup_sch, cosine_sch], milestones=[num_warmup_steps])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    os.makedirs(save_dir, exist_ok=True)
    latest_ckpt_path = os.path.join(save_dir, 'latest_checkpoint.pt')
    start_epoch = 0
    best_valid_recall10 = 0.0
    early_stop_counter = 0
    resumed = False
    ckpt = None
    if resume and os.path.exists(latest_ckpt_path):
        logger.info(f'Resuming from checkpoint: {latest_ckpt_path}')
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_valid_recall10 = ckpt['best_valid_recall10']
        early_stop_counter = ckpt['early_stop_counter']
        torch.set_rng_state(ckpt['torch_rng_state'].cpu())
        if torch.cuda.is_available() and ckpt.get('cuda_rng_state') is not None:
            try:
                torch.cuda.set_rng_state_all([t.cpu() for t in ckpt['cuda_rng_state']])
            except RuntimeError as e:
                logger.warning(f'  Failed to restore cuda_rng_state, skipping: {e}')
        np.random.set_state(ckpt['numpy_rng_state'])
        _random_mod.setstate(ckpt['python_rng_state'])
        resumed = True
        logger.info(f'  resumed at epoch={start_epoch}, best_valid_recall10={best_valid_recall10:.4f}, early_stop_counter={early_stop_counter}')
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if resumed:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        if scheduler is not None and ckpt.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        del ckpt
    if start_epoch >= epochs:
        logger.info(f'start_epoch={start_epoch} >= epochs={epochs}; skipping training and running the final test evaluation only')
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', dtype=_amp_dtype, enabled=use_amp):
                loss, _ = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, temperature=temperature)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        logger.info(f'Epoch {epoch} loss={avg_loss:.4f}')
        stop_now = False
        if (epoch + 1) % eval_valid_every_n_epochs == 0:
            valid_predictions = evaluate_session_tiger(model, valid_ds, device, codebook_size, sem_id_dim, max_history_tokens, beam_size=beam_size, eval_batch_size=infer_batch_size, history_sets=history_sets, amp_dtype=_amp_dtype, logit_processor=logit_processor)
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
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None, 'scaler_state_dict': scaler.state_dict(), 'best_valid_recall10': best_valid_recall10, 'early_stop_counter': early_stop_counter, 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'numpy_rng_state': np.random.get_state(), 'python_rng_state': _random_mod.getstate()}, latest_ckpt_path)
        _trace_dir = os.environ.get('TIGER_EPOCH_CKPT_DIR')
        if _trace_dir:
            os.makedirs(_trace_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(_trace_dir, f'epoch_{epoch:02d}.pt'))
        if stop_now:
            logger.info(f'Early stop at epoch {epoch}')
            break
    best_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    test_predictions = evaluate_session_tiger(model, test_ds, device, codebook_size, sem_id_dim, max_history_tokens, beam_size=beam_size, eval_batch_size=infer_batch_size, history_sets=test_history_sets, amp_dtype=_amp_dtype, logit_processor=logit_processor)
    test_metrics = compute_repeat_explore_metrics(test_predictions)
    logger.info('Final Test: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in test_metrics.items() if not k.startswith('per_user'))))
    pred_path = os.path.join(save_dir, 'test_predictions.pkl')
    with open(pred_path, 'wb') as f:
        pickle.dump(test_predictions, f)
    metrics_path = os.path.join(save_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({k: v for k, v in test_metrics.items() if k != 'per_user'}, f, indent=2)
    logger.info(f'Saved predictions → {pred_path}')
    logger.info(f'Saved metrics     → {metrics_path}')
    if wandb_logging:
        import wandb
        wandb.finish()
    del model, optimizer
    import gc as _gc
    _gc.collect()
    import torch as _torch
    if _torch.cuda.is_available():
        _torch.cuda.empty_cache()
        _torch.cuda.synchronize()
if __name__ == '__main__':
    parse_config()
    train()
