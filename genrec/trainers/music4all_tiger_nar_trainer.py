import json
import os
import pickle
from pathlib import Path
from typing import List
import gin
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.models.tiger_nar import TigerNAR
from genrec.modules.utils import setup_logger
from genrec.data.music4all_tiger import Music4AllTIGERDataset, history_track_id_set
from genrec.trainers.music4all_tiger_trainer import tiger_train_collate, tiger_eval_collate, build_sid_to_track_id_map
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics

def nar_codes_to_track_ids(pred_codes: torch.Tensor, sid_to_track_id: dict, k_target: int=10) -> List[str]:
    track_ids = []
    seen = set()
    for sid in pred_codes.cpu().tolist():
        sid_tuple = tuple(sid)
        if sid_tuple in seen:
            continue
        seen.add(sid_tuple)
        tid = sid_to_track_id.get(sid_tuple)
        if tid is None:
            continue
        track_ids.append(tid)
        if len(track_ids) >= k_target:
            break
    return track_ids

def evaluate_session_tiger_nar_full(model: TigerNAR, dataset: Music4AllTIGERDataset, device: torch.device, codebook_size: int, sem_id_dim: int, max_history_tokens: int, eval_batch_size: int=64, k_target: int=10, history_sets: dict=None) -> dict:
    model.eval()
    codes = np.asarray(dataset.codebooks, dtype=np.int64)
    track_ids = list(dataset.track_id_list)
    seen, rep = (set(), [])
    for i, row in enumerate(codes):
        key = tuple((int(x) for x in row))
        if key not in seen:
            seen.add(key)
            rep.append(i)
    rep_idx_np = np.asarray(rep, dtype=np.int64)
    codes_t = torch.from_numpy(codes[rep_idx_np]).to(device)
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(list(range(len(dataset.samples))), batch_size=eval_batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([dataset.samples[i] for i in idxs]))
    predictions = {}
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc='TIGER-NAR eval (full scoring)'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            head_logits = model._head_logits(input_ids, attention_mask)
            lp = [F.log_softmax(h.float(), dim=-1) for h in head_logits]
            scores = torch.zeros(input_ids.size(0), codes_t.size(0), device=device)
            for d in range(sem_id_dim):
                scores += lp[d][:, codes_t[:, d]]
            top = scores.topk(k_target, dim=-1).indices.cpu().numpy()
            for i, meta_i in enumerate(batch['meta']):
                entry = {'rec_track_ids': [track_ids[int(rep_idx_np[x])] for x in top[i]], 'target_track_ids': meta_i['target_track_ids'], 'is_repeat_flags': meta_i['is_repeat_flags']}
                if history_sets is not None:
                    uid_str = str(meta_i['user_id'])
                    if uid_str in history_sets:
                        entry['user_history_set'] = history_sets[uid_str]
                predictions[meta_i['user_id']] = entry
    return predictions

def evaluate_session_tiger_nar(model: TigerNAR, dataset: Music4AllTIGERDataset, device: torch.device, codebook_size: int, sem_id_dim: int, max_history_tokens: int, eval_batch_size: int=64, per_head_topb: int=10, k_target: int=10, search_k: int=200, max_retries: int=2, history_sets: dict=None) -> dict:
    model.eval()
    sid_to_track_id = build_sid_to_track_id_map(dataset.codebooks, dataset.track_id_list)
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(list(range(len(dataset.samples))), batch_size=eval_batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([dataset.samples[i] for i in idxs]))
    predictions = {}
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc='TIGER-NAR eval'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            meta = batch['meta']
            B_cur = input_ids.size(0)
            final_track_ids = [None] * B_cur
            remaining_idx = list(range(B_cur))
            cur_topb = per_head_topb
            attempt = 0
            while remaining_idx:
                sub_input_ids = input_ids[remaining_idx]
                sub_attention_mask = attention_mask[remaining_idx]
                topk_codes, _ = model.predict_topk(sub_input_ids, attention_mask=sub_attention_mask, k=min(search_k, cur_topb ** sem_id_dim), per_head_topb=cur_topb)
                still_remaining = []
                is_last_attempt = attempt >= max_retries
                for j, i in enumerate(remaining_idx):
                    rec_track_ids = nar_codes_to_track_ids(topk_codes[j], sid_to_track_id, k_target=k_target)
                    if len(rec_track_ids) < k_target and (not is_last_attempt):
                        still_remaining.append(i)
                    else:
                        final_track_ids[i] = rec_track_ids
                remaining_idx = still_remaining
                cur_topb *= 2
                attempt += 1
            for i, meta_i in enumerate(meta):
                uid = meta_i['user_id']
                entry = {'rec_track_ids': final_track_ids[i], 'target_track_ids': meta_i['target_track_ids'], 'is_repeat_flags': meta_i['is_repeat_flags']}
                if history_sets is not None:
                    uid_str = str(uid)
                    if uid_str in history_sets:
                        entry['user_history_set'] = history_sets[uid_str]
                predictions[uid] = entry
    return predictions

@gin.configurable
def train(epochs: int=200, batch_size: int=256, infer_batch_size: int=64, learning_rate: float=0.0001, weight_decay: float=0.0, processed_dir: str='processed', sid_type: str='content', l_history: int=20, k_target: int=10, min_sessions: int=50, fast: bool=False, max_users: int=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, num_layers: int=4, num_decoder_layers: int=4, d_model: int=128, d_ff: int=1024, num_heads: int=6, d_kv: int=64, dropout_rate: float=0.1, feed_forward_proj: str='relu', codebook_size: int=256, sem_id_dim: int=4, per_head_topb: int=10, full_scoring: bool=False, early_stop_patience: int=3, eval_valid_every_n_epochs: int=1, save_dir: str='out/tiger_nar/music4all/content', wandb_logging: bool=False, seed: int=42) -> None:
    logger = setup_logger(save_dir, name=f'tiger_nar_{sid_type}')
    logger.info(f'seed={seed}')
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random as _random_mod
    _random_mod.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}, sid_type: {sid_type}')
    vocab_size = codebook_size * sem_id_dim + 1
    max_history_tokens = l_history * k_target * sem_id_dim
    model_config = {'num_layers': num_layers, 'num_decoder_layers': num_decoder_layers, 'd_model': d_model, 'd_ff': d_ff, 'num_heads': num_heads, 'd_kv': d_kv, 'dropout_rate': dropout_rate, 'vocab_size': vocab_size, 'pad_token_id': 0, 'eos_token_id': 0, 'feed_forward_proj': feed_forward_proj, 'sem_id_dim': sem_id_dim, 'codebook_size': codebook_size}
    split_kwargs = dict(l_history=l_history, k_target=k_target, min_sessions=min_sessions, fast=fast, max_users=max_users, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions, train_step=train_step)

    def _make_ds(split):
        return Music4AllTIGERDataset(root=processed_dir, sid_type=sid_type, train_test_split=split, **split_kwargs)
    train_ds = _make_ds('train')
    valid_ds = _make_ds('valid')
    test_ds = _make_ds('test')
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
    model = TigerNAR(model_config).to(device)
    total_params, emb_params = model.num_parameters
    logger.info(f'Params: {total_params:,} (emb: {emb_params:,})')
    if device.type == 'cuda':
        model.tiger.model.encoder.enable_gradient_checkpointing()
        logger.info('Gradient checkpointing enabled on encoder')
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    os.makedirs(save_dir, exist_ok=True)
    best_valid_recall10 = 0.0
    early_stop_counter = 0
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            raw_targets = batch['raw_targets'].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, raw_targets=raw_targets)
            scaler.scale(out.loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += out.loss.item()
        avg_loss = total_loss / len(train_loader)
        logger.info(f'Epoch {epoch} loss={avg_loss:.4f}')
        if (epoch + 1) % eval_valid_every_n_epochs != 0:
            continue
        if full_scoring:
            valid_predictions = evaluate_session_tiger_nar_full(model, valid_ds, device, codebook_size, sem_id_dim, max_history_tokens, eval_batch_size=infer_batch_size, history_sets=history_sets)
        else:
            valid_predictions = evaluate_session_tiger_nar(model, valid_ds, device, codebook_size, sem_id_dim, max_history_tokens, eval_batch_size=infer_batch_size, per_head_topb=per_head_topb, history_sets=history_sets)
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
            logger.info(f'Early stop at epoch {epoch}')
            break
    best_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    if full_scoring:
        test_predictions = evaluate_session_tiger_nar_full(model, test_ds, device, codebook_size, sem_id_dim, max_history_tokens, eval_batch_size=infer_batch_size, history_sets=test_history_sets)
    else:
        test_predictions = evaluate_session_tiger_nar(model, test_ds, device, codebook_size, sem_id_dim, max_history_tokens, eval_batch_size=infer_batch_size, per_head_topb=per_head_topb, history_sets=test_history_sets)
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
    del model, optimizer
    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
if __name__ == '__main__':
    from genrec.modules.utils import parse_config
    parse_config()
    train()
