import json
import os
import pickle
import sys
from pathlib import Path
import gin
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.optimization import get_cosine_schedule_with_warmup
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from genrec.models.rpg import RPGModel
from genrec.modules.utils import parse_config, setup_logger
from genrec.data.music4all_rpg import Music4AllRPGDataset, music4all_rpg_train_collate, music4all_rpg_eval_collate
from genrec.trainers.trainer_utils import setup_accelerator, setup_wandb, set_seed
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics

def evaluate_session_rpg(model: RPGModel, dataloader: DataLoader, device: torch.device, id_to_track: dict, top_k: int=10, history_sets: dict=None, use_graph: bool=False) -> dict:
    model.eval()
    model.use_graph_decoding = use_graph
    predictions = {}
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='RPG eval'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            seq_lens = batch['seq_lens'].to(device)
            B = input_ids.size(0)
            preds = model.generate(input_ids, attention_mask, seq_lens, n_return=top_k)
            if isinstance(preds, tuple):
                preds, _ = preds
            preds = preds.squeeze(-1).cpu().tolist()
            for i in range(B):
                uid = batch['user_ids'][i]
                rec_track_ids = [id_to_track.get(iid) for iid in preds[i]]
                entry = {'rec_track_ids': rec_track_ids, 'target_track_ids': batch['target_track_ids'][i], 'is_repeat_flags': batch['is_repeat_flags'][i]}
                if history_sets is not None:
                    uid_str = str(uid)
                    if uid_str in history_sets:
                        entry['user_history_set'] = history_sets[uid_str]
                predictions[uid] = entry
    model.use_graph_decoding = False
    return predictions

@gin.configurable
def train_rpg(n_embd: int=256, n_layer: int=2, n_head: int=4, n_inner: int=512, temperature: float=0.07, embd_pdrop: float=0.2, attn_pdrop: float=0.2, resid_pdrop: float=0.0, epochs: int=50, batch_size: int=256, eval_batch_size: int=64, learning_rate: float=0.0001, weight_decay: float=0.01, warmup_steps: int=5000, max_grad_norm: float=1.0, patience: int=20, eval_every_epoch: int=1, processed_dir: str='processed', sid_type: str='rpg', codebook_size: int=256, l_history: int=20, k_target: int=10, min_sessions: int=50, fast: bool=False, max_users: int=None, n_test_sessions: int=10, n_valid_sessions: int=5, train_step: int=5, top_k: int=10, eval_with_graph: bool=True, graph_eval_batch_size: int=32, save_dir: str='out/rpg/music4all/seed42', wandb_logging: bool=False, wandb_project: str='rpg_music4all', amp: bool=True, mixed_precision_type: str='bf16', num_workers: int=4, seed: int=42) -> None:
    logger = setup_logger(save_dir, name='rpg_music4all')
    logger.info(f'seed={seed}')
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)
    device = accelerator.device
    if wandb_logging and accelerator.is_main_process:
        setup_wandb(project=wandb_project, config=locals())
    import pickle as _pkl
    sessions_path = Path(processed_dir) / 'user_sessions.pkl'
    with open(sessions_path, 'rb') as f:
        _all_sessions = _pkl.load(f)
    _cutoff = n_test_sessions + n_valid_sessions
    history_sets, test_history_sets = ({}, {})
    for uid, sessions in _all_sessions.items():
        n = len(sessions)
        if n > _cutoff:
            for sess_i in range(n_valid_sessions):
                target_idx = n - _cutoff + sess_i
                history_sets[f'{uid}@{sess_i}'] = frozenset((tid for s in sessions[:target_idx] for tid in s['track_ids']))
        if n > n_test_sessions:
            for sess_i in range(n_test_sessions):
                target_idx = n - n_test_sessions + sess_i
                test_history_sets[f'{uid}@{sess_i}'] = frozenset((tid for s in sessions[:target_idx] for tid in s['track_ids']))
    ds_kwargs = dict(root=processed_dir, sid_type=sid_type, l_history=l_history, k_target=k_target, min_sessions=min_sessions, fast=fast, max_users=max_users, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions, train_step=train_step, codebook_size=codebook_size)
    train_ds = Music4AllRPGDataset(train_test_split='train', **ds_kwargs)
    valid_ds = Music4AllRPGDataset(train_test_split='valid', **ds_kwargs)
    test_ds = Music4AllRPGDataset(train_test_split='test', **ds_kwargs)
    n_codebook = train_ds.n_codebook
    max_seq_len = l_history * k_target
    num_items = train_ds.num_items
    id_to_track = train_ds.id_to_track
    logger.info(f'n_items={num_items}, n_codebook={n_codebook}, train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}')
    collate_train = lambda b: music4all_rpg_train_collate(b, max_seq_len)
    collate_eval = lambda b: music4all_rpg_eval_collate(b, max_seq_len)
    eval_num_workers = min(2, num_workers)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True, collate_fn=collate_train)
    valid_dl = DataLoader(valid_ds, batch_size=eval_batch_size, shuffle=False, num_workers=eval_num_workers, pin_memory=True, collate_fn=collate_eval)
    test_dl = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=eval_num_workers, pin_memory=True, collate_fn=collate_eval)
    item_id2tokens = train_ds.item_id2tokens.to(device)
    model = RPGModel(n_items=num_items + 1, n_codebook=n_codebook, codebook_size=codebook_size, item_id2tokens=item_id2tokens, n_embd=n_embd, n_layer=n_layer, n_head=n_head, n_inner=n_inner, max_seq_len=max_seq_len, temperature=temperature, embd_pdrop=embd_pdrop, attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop)
    logger.info(model.n_parameters_str)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_dl, valid_dl, test_dl = accelerator.prepare(train_dl, valid_dl, test_dl)
    total_steps = len(train_dl) * epochs
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    os.makedirs(save_dir, exist_ok=True)
    best_recall = 0.0
    wait = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_dl, desc=f'Epoch {epoch}', disable=not accelerator.is_main_process)
        for batch in pbar:
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            labels = batch['labels']
            out = model(input_ids, attention_mask, labels=labels)
            loss = out['loss']
            accelerator.backward(loss)
            if max_grad_norm > 0:
                accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        logger.info(f'Epoch {epoch} loss={epoch_loss / len(train_dl):.4f}')
        if (epoch + 1) % eval_every_epoch != 0:
            continue
        model.eval()
        valid_predictions = evaluate_session_rpg(accelerator.unwrap_model(model), valid_dl, device, id_to_track, top_k, history_sets=history_sets)
        valid_metrics = compute_repeat_explore_metrics(valid_predictions)
        recall = valid_metrics.get(f'Recall@{top_k}', 0.0)
        logger.info(f'Epoch {epoch} Valid: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in valid_metrics.items() if not k.startswith('per_user'))))
        if recall > best_recall:
            best_recall = recall
            wait = 0
            torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(save_dir, 'best_model.pt'))
            logger.info(f'  New best Recall@{top_k}={best_recall:.4f}')
        else:
            wait += 1
            if wait >= patience:
                logger.info(f'Early stop at epoch {epoch}')
                break
    best_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_path):
        accelerator.unwrap_model(model).load_state_dict(torch.load(best_path, map_location=device))
    test_predictions = evaluate_session_rpg(accelerator.unwrap_model(model), test_dl, device, id_to_track, top_k, history_sets=test_history_sets)
    test_metrics = compute_repeat_explore_metrics(test_predictions)
    logger.info('Test: ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in test_metrics.items() if not k.startswith('per_user'))))
    with open(os.path.join(save_dir, 'test_predictions.pkl'), 'wb') as f:
        pickle.dump(test_predictions, f)
    save_metrics = {k: v for k, v in test_metrics.items() if k != 'per_user'}
    with open(os.path.join(save_dir, 'test_metrics.json'), 'w') as f:
        json.dump(save_metrics, f, indent=2)
    logger.info(f'Saved to {save_dir}')
    if eval_with_graph:
        graph_test_dl = DataLoader(test_ds, batch_size=graph_eval_batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_eval)
        graph_test_dl = accelerator.prepare(graph_test_dl)
        graph_test_predictions = evaluate_session_rpg(accelerator.unwrap_model(model), graph_test_dl, device, id_to_track, top_k, history_sets=test_history_sets, use_graph=True)
        graph_test_metrics = compute_repeat_explore_metrics(graph_test_predictions)
        logger.info('Test (graph): ' + ', '.join((f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in graph_test_metrics.items() if not k.startswith('per_user'))))
        with open(os.path.join(save_dir, 'test_predictions_graph.pkl'), 'wb') as f:
            pickle.dump(graph_test_predictions, f)
        save_graph_metrics = {k: v for k, v in graph_test_metrics.items() if k != 'per_user'}
        with open(os.path.join(save_dir, 'test_metrics_graph.json'), 'w') as f:
            json.dump(save_graph_metrics, f, indent=2)
        logger.info(f'Saved graph-decoded results to {save_dir}')
    if hasattr(accelerator, 'free_memory'):
        accelerator.free_memory()
    del model, optimizer, train_dl, valid_dl, test_dl, accelerator
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
if __name__ == '__main__':
    parse_config()
    train_rpg()
