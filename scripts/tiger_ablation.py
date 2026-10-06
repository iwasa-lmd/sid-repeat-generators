import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import logging
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
from genrec.decode.catalog_trie import build_catalog_processor, combine
from genrec.models.tiger import Tiger
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate, sids_to_track_ids, evaluate_session_tiger
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
CATALOG_PROC = None
DEFAULT_MODEL_CONFIG = {'num_layers': 4, 'num_decoder_layers': 4, 'd_model': 128, 'd_ff': 1024, 'num_heads': 6, 'd_kv': 64, 'dropout_rate': 0.1, 'vocab_size': 1025, 'pad_token_id': 0, 'eos_token_id': 0, 'feed_forward_proj': 'relu', 'sem_id_dim': 4}
DEFAULT_DATASET_CONFIG = {'sid_type': 'content', 'l_history': 20, 'k_target': 10, 'min_sessions': 50, 'n_test_sessions': 10, 'n_valid_sessions': 5, 'train_step': 5, 'codebook_size': 256, 'sem_id_dim': 4}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--out_dir', default='results/ablation')
    p.add_argument('--experiments', default='E1,E2,E3,E4,E7')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--n_sample', type=int, default=500)
    p.add_argument('--fast', action='store_true')
    p.add_argument('--lambdas', default=None)
    p.add_argument('--unconstrained', action='store_true')
    return p.parse_args()

def load_model(checkpoint_path: str, device: torch.device) -> Tiger:
    model = Tiger(DEFAULT_MODEL_CONFIG).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    logger.info(f'Loaded checkpoint: {checkpoint_path}')
    return model

def load_dataset(processed_dir: str, fast: bool) -> Tuple[Music4AllTIGERDataset, dict]:
    cfg = DEFAULT_DATASET_CONFIG
    test_ds = Music4AllTIGERDataset(root=processed_dir, sid_type=cfg['sid_type'], train_test_split='test', l_history=cfg['l_history'], k_target=cfg['k_target'], min_sessions=cfg['min_sessions'], fast=fast, n_test_sessions=cfg['n_test_sessions'], n_valid_sessions=cfg['n_valid_sessions'], train_step=cfg['train_step'])
    user_sessions = test_ds._user_sessions
    n_test = cfg['n_test_sessions']
    sample_history_sets: dict = {}
    for s in test_ds.samples:
        uid_str = str(s['user_id'])
        parts = uid_str.split('@')
        base_uid = int(parts[0])
        sess_i = int(parts[1]) if len(parts) > 1 else 0
        sessions = user_sessions.get(base_uid)
        if sessions is None:
            continue
        n = len(sessions)
        target_idx = n - n_test + sess_i
        if 0 <= target_idx < n:
            sample_history_sets[uid_str] = frozenset((tid for sess in sessions[:target_idx] for tid in sess['track_ids']))
    logger.info(f'sample_history_sets: {len(sample_history_sets)} samples')
    return (test_ds, sample_history_sets)

def build_history_sids_map(test_ds: Music4AllTIGERDataset) -> Dict[str, Set[Tuple]]:
    cfg = DEFAULT_DATASET_CONFIG
    n_test = cfg['n_test_sessions']
    sid_index = test_ds.sid_index
    user_sessions = test_ds._user_sessions
    history_sids_map: Dict[str, Set[Tuple]] = {}
    for s in test_ds.samples:
        uid_str = str(s['user_id'])
        parts = uid_str.split('@')
        base_uid = int(parts[0])
        sess_i = int(parts[1]) if len(parts) > 1 else 0
        sessions = user_sessions.get(base_uid)
        if sessions is None:
            continue
        n = len(sessions)
        target_idx = n - n_test + sess_i
        if not 0 <= target_idx < n:
            continue
        sids = set()
        for sess in sessions[:target_idx]:
            for tid in sess['track_ids']:
                if tid in sid_index:
                    sids.add(tuple(sid_index[tid]))
        history_sids_map[uid_str] = sids
    return history_sids_map

def run_eval(model: Tiger, test_ds: Music4AllTIGERDataset, sample_history_sets: dict, device: torch.device, batch_size: int=32, num_beams: int=20, do_sample: bool=False, temperature: float=1.0, top_k: int=0, top_p: float=1.0, num_return_sequences: Optional[int]=None, logit_processor=None) -> dict:
    cfg = DEFAULT_DATASET_CONFIG
    codebook_size = cfg['codebook_size']
    sem_id_dim = cfg['sem_id_dim']
    max_history_tokens = cfg['l_history'] * cfg['k_target'] * sem_id_dim
    K = num_return_sequences if num_return_sequences is not None else num_beams
    model.eval()
    predictions = {}
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(list(range(len(test_ds.samples))), batch_size=batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([test_ds.samples[i] for i in idxs]))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc=f'eval beam={num_beams} sample={do_sample}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B_cur = input_ids.size(0)
            preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=num_beams, do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p, num_return_sequences=K, logit_processor=combine(CATALOG_PROC, logit_processor))
            preds = preds[:, 1:]
            preds = preds.reshape(B_cur, K, sem_id_dim).cpu()
            for i, meta in enumerate(batch['meta']):
                uid = meta['user_id']
                rec_track_ids = sids_to_track_ids(preds[i], test_ds.codebooks, test_ds.track_id_list, codebook_size, sem_id_dim)
                entry = {'rec_track_ids': rec_track_ids, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags']}
                uid_str = str(uid)
                if uid_str in sample_history_sets:
                    entry['user_history_set'] = sample_history_sets[uid_str]
                predictions[uid] = entry
    return compute_repeat_explore_metrics(predictions)

def run_E1(model, test_ds, sample_history_sets, device, batch_size):
    logger.info('=== E1: beam width sweep ===')
    beam_widths = [10, 20, 50, 100, 200, 500]
    results = {}
    max_expanded = batch_size * 100
    for beam in beam_widths:
        safe_bs = max(1, max_expanded // beam)
        logger.info(f'  beam={beam}  batch_size={safe_bs}')
        metrics = run_eval(model, test_ds, sample_history_sets, device, batch_size=safe_bs, num_beams=beam, num_return_sequences=beam)
        results[f'beam_{beam}'] = metrics
        logger.info(f"  beam={beam}: Recall@10={metrics.get('Recall@10', float('nan')):.4f}  NDCG@10={metrics.get('NDCG@10', float('nan')):.4f}  Recall^Rep@10={metrics.get('Recall^Rep@10', float('nan')):.4f}  Recall^Exp@10={metrics.get('Recall^Exp@10', float('nan')):.6f}  NDCG^Exp@10={metrics.get('NDCG^Exp@10', float('nan')):.6f}  RepRatio_pred={metrics.get('RepRatio_pred', float('nan')):.4f}  RepRatio_truth={metrics.get('RepRatio_truth', float('nan')):.4f}  RepBias={metrics.get('RepBias', float('nan')):.4f}")
    return results

def run_E2(model, test_ds, sample_history_sets, device, batch_size):
    logger.info('=== E2: sampling inference ===')
    configs = [{'name': 'beam_20', 'num_beams': 20, 'do_sample': False}, {'name': 'temp_0.8', 'do_sample': True, 'temperature': 0.8, 'num_return_sequences': 20}, {'name': 'temp_1.0', 'do_sample': True, 'temperature': 1.0, 'num_return_sequences': 20}, {'name': 'temp_1.2', 'do_sample': True, 'temperature': 1.2, 'num_return_sequences': 20}, {'name': 'temp_1.5', 'do_sample': True, 'temperature': 1.5, 'num_return_sequences': 20}, {'name': 'topk_10', 'do_sample': True, 'top_k': 10, 'num_return_sequences': 20}, {'name': 'topk_50', 'do_sample': True, 'top_k': 50, 'num_return_sequences': 20}, {'name': 'nucleus_0.9', 'do_sample': True, 'top_p': 0.9, 'num_return_sequences': 20}, {'name': 'nucleus_0.95', 'do_sample': True, 'top_p': 0.95, 'num_return_sequences': 20}]
    results = {}
    for cfg in configs:
        name = cfg.pop('name')
        logger.info(f'  {name}: {cfg}')
        metrics = run_eval(model, test_ds, sample_history_sets, device, batch_size=batch_size, num_beams=cfg.get('num_beams', 1), do_sample=cfg.get('do_sample', False), temperature=cfg.get('temperature', 1.0), top_k=cfg.get('top_k', 0), top_p=cfg.get('top_p', 1.0), num_return_sequences=cfg.get('num_return_sequences', None))
        results[name] = metrics
        logger.info(f"  {name}: Recall@10={metrics.get('Recall@10', float('nan')):.4f}  NDCG@10={metrics.get('NDCG@10', float('nan')):.4f}  Recall^Rep@10={metrics.get('Recall^Rep@10', float('nan')):.4f}  Recall^Exp@10={metrics.get('Recall^Exp@10', float('nan')):.6f}  NDCG^Exp@10={metrics.get('NDCG^Exp@10', float('nan')):.6f}  RepRatio_pred={metrics.get('RepRatio_pred', float('nan')):.4f}  RepRatio_truth={metrics.get('RepRatio_truth', float('nan')):.4f}  RepBias={metrics.get('RepBias', float('nan')):.4f}")
    return results

def run_E3(model, test_ds, sample_history_sets, history_sids_map, device, batch_size):
    logger.info('=== E3: copy rate ===')
    cfg = DEFAULT_DATASET_CONFIG
    codebook_size = cfg['codebook_size']
    sem_id_dim = cfg['sem_id_dim']
    max_history_tokens = cfg['l_history'] * cfg['k_target'] * sem_id_dim
    model.eval()
    exact_matches = []
    prefix_c1_matches = []
    prefix_c12_matches = []
    prefix_c123_matches = []
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(list(range(len(test_ds.samples))), batch_size=batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([test_ds.samples[i] for i in idxs]))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc='E3 copy rate'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B_cur = input_ids.size(0)
            num_beams = 20
            preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=num_beams, logit_processor=CATALOG_PROC)
            preds = preds[:, 1:]
            preds = preds.reshape(B_cur, num_beams, sem_id_dim).cpu().numpy()
            raw_preds = preds.copy()
            for j in range(sem_id_dim):
                raw_preds[:, :, j] = preds[:, :, j] - j * codebook_size - 1
            for i, meta in enumerate(batch['meta']):
                uid = meta['user_id']
                uid_str = str(uid)
                history_sids = history_sids_map.get(uid_str, set())
                history_c1 = {s[0] for s in history_sids}
                history_c12 = {s[:2] for s in history_sids}
                history_c123 = {s[:3] for s in history_sids}
                seen = set()
                selected = []
                for k in range(num_beams):
                    sid_t = tuple(raw_preds[i, k].tolist())
                    if sid_t not in seen:
                        seen.add(sid_t)
                        selected.append(sid_t)
                    if len(selected) >= 10:
                        break
                if not selected:
                    continue
                exact_rate = sum((1 for s in selected if s in history_sids)) / len(selected)
                c1_rate = sum((1 for s in selected if s[0] in history_c1)) / len(selected)
                c12_rate = sum((1 for s in selected if s[:2] in history_c12)) / len(selected)
                c123_rate = sum((1 for s in selected if s[:3] in history_c123)) / len(selected)
                exact_matches.append(exact_rate)
                prefix_c1_matches.append(c1_rate)
                prefix_c12_matches.append(c12_rate)
                prefix_c123_matches.append(c123_rate)
    results = {'exact_match_rate': float(np.mean(exact_matches)) if exact_matches else float('nan'), 'prefix_c1_rate': float(np.mean(prefix_c1_matches)) if prefix_c1_matches else float('nan'), 'prefix_c12_rate': float(np.mean(prefix_c12_matches)) if prefix_c12_matches else float('nan'), 'prefix_c123_rate': float(np.mean(prefix_c123_matches)) if prefix_c123_matches else float('nan'), 'n_users': len(exact_matches)}
    logger.info(f"E3 results: exact={results['exact_match_rate']:.4f}, c1={results['prefix_c1_rate']:.4f}, c1c2={results['prefix_c12_rate']:.4f}, c1c2c3={results['prefix_c123_rate']:.4f}")
    return results

def run_E4(model, test_ds, history_sids_map, device, batch_size, n_sample):
    logger.info('=== E4: generation probability analysis ===')
    cfg = DEFAULT_DATASET_CONFIG
    codebook_size = cfg['codebook_size']
    sem_id_dim = cfg['sem_id_dim']
    max_history_tokens = cfg['l_history'] * cfg['k_target'] * sem_id_dim
    model.eval()
    all_samples = test_ds.samples
    if n_sample is not None and n_sample < len(all_samples):
        seen_uids = set()
        selected_indices = []
        for idx, s in enumerate(all_samples):
            uid = int(str(s['user_id']).split('@')[0])
            if uid not in seen_uids:
                seen_uids.add(uid)
                selected_indices.append(idx)
            if len(selected_indices) >= n_sample:
                break
        sample_indices = selected_indices
    else:
        sample_indices = list(range(len(all_samples)))
    step_results = {step: {'history_mass': [], 'entropy': [], 'topk_is_history': []} for step in range(sem_id_dim)}
    collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
    eval_loader = DataLoader(sample_indices, batch_size=batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([all_samples[i] for i in idxs]))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(eval_loader, desc='E4 prob distribution'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B_cur = input_ids.size(0)
            enc_out = model.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
            decoder_input_ids = torch.full((B_cur, 1), 0, dtype=torch.long, device=device)
            past_kv = None
            generated_raw = []
            for step in range(sem_id_dim):
                out = model.model(encoder_outputs=enc_out, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids if past_kv is None else decoder_input_ids[:, -1:], use_cache=True, past_key_values=past_kv)
                past_kv = out.past_key_values
                logits = out.logits[:, -1, :].float()
                cb_idx = step % sem_id_dim
                offset_start = cb_idx * codebook_size + 1
                offset_end = (cb_idx + 1) * codebook_size + 1
                probs_full = F.softmax(logits, dim=-1)
                for b, meta in enumerate(batch['meta']):
                    uid_str = str(meta['user_id'])
                    history_sids = history_sids_map.get(uid_str, set())
                    history_codes_at_step = {s[step] for s in history_sids}
                    p_full = probs_full[b]
                    history_mass = sum((float(p_full[c + cb_idx * codebook_size + 1].item()) for c in history_codes_at_step if 0 <= c + cb_idx * codebook_size + 1 < logits.shape[1]))
                    step_p = p_full[offset_start:offset_end].cpu().numpy()
                    step_p = step_p / (step_p.sum() + 1e-12)
                    entropy = float(-np.sum(step_p * np.log(step_p + 1e-12)))
                    topk_offset = int(p_full[offset_start:offset_end].argmax().item())
                    topk_is_history = topk_offset in history_codes_at_step
                    step_results[step]['history_mass'].append(float(history_mass))
                    step_results[step]['entropy'].append(entropy)
                    step_results[step]['topk_is_history'].append(float(topk_is_history))
                next_token_raw = probs_full[:, offset_start:offset_end].argmax(dim=-1)
                next_token_offset = next_token_raw + offset_start
                generated_raw.append(next_token_raw.cpu())
                decoder_input_ids = torch.cat([decoder_input_ids, next_token_offset.unsqueeze(1)], dim=-1)
    agg = {}
    for step in range(sem_id_dim):
        r = step_results[step]
        agg[f'step_{step}'] = {'history_mass_mean': float(np.mean(r['history_mass'])), 'history_mass_std': float(np.std(r['history_mass'])), 'entropy_mean': float(np.mean(r['entropy'])), 'topk_is_history_rate': float(np.mean(r['topk_is_history'])), 'n_samples': len(r['history_mass'])}
        logger.info(f"E4 step={step} (c{step + 1}): history_mass={agg[f'step_{step}']['history_mass_mean']:.4f}, entropy={agg[f'step_{step}']['entropy_mean']:.4f}, topk_is_history={agg[f'step_{step}']['topk_is_history_rate']:.4f}")
    return agg

class HistorySuppressLogitProcessor:

    def __init__(self, batch_history_raw_sids: List[Set[Tuple]], lambda_val: float, batch_size: int, num_beams: int, sem_id_dim: int, codebook_size: int):
        self.lambda_val = lambda_val
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.sem_id_dim = sem_id_dim
        self.codebook_size = codebook_size
        self.prefix_to_next: List[Dict[Tuple, Set[int]]] = []
        for sids in batch_history_raw_sids:
            p2n: Dict[Tuple, Set[int]] = {}
            for sid in sids:
                for depth in range(len(sid)):
                    prefix = tuple(sid[:depth])
                    next_code = sid[depth]
                    p2n.setdefault(prefix, set()).add(next_code)
            self.prefix_to_next.append(p2n)

    def __call__(self, step: int, logits: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        B = self.batch_size
        K = self.num_beams
        cb_idx = step % self.sem_id_dim
        for b in range(B):
            if b >= len(self.prefix_to_next):
                break
            p2n = self.prefix_to_next[b]
            if not p2n:
                continue
            for k in range(K):
                idx = b * K + k
                if idx >= logits.shape[0]:
                    break
                generated_offsets = decoder_input_ids[idx, 1:step + 1]
                raw_prefix = []
                for pos, offset_token in enumerate(generated_offsets.tolist()):
                    cb = pos % self.sem_id_dim
                    raw = offset_token - cb * self.codebook_size - 1
                    raw_prefix.append(raw)
                prefix_tuple = tuple(raw_prefix)
                if prefix_tuple not in p2n:
                    continue
                next_raw_codes = p2n[prefix_tuple]
                for raw_code in next_raw_codes:
                    offset_token = raw_code + cb_idx * self.codebook_size + 1
                    if 0 <= offset_token < logits.shape[1]:
                        if self.lambda_val == float('inf'):
                            logits[idx, offset_token] = float('-inf')
                        else:
                            logits[idx, offset_token] = logits[idx, offset_token] - self.lambda_val
        return logits

def run_E7(model, test_ds, sample_history_sets, history_sids_map, device, batch_size, lambdas=None):
    logger.info('=== E7: history SID suppression ===')
    cfg = DEFAULT_DATASET_CONFIG
    codebook_size = cfg['codebook_size']
    sem_id_dim = cfg['sem_id_dim']
    max_history_tokens = cfg['l_history'] * cfg['k_target'] * sem_id_dim
    num_beams = 20
    if lambdas is None:
        lambdas = [0.0, 0.5, 1.0, 2.0, float('inf')]
    results = {}
    for lam in lambdas:
        lam_name = 'inf' if lam == float('inf') else str(lam)
        logger.info(f'  λ={lam_name}')
        model.eval()
        predictions = {}
        collate_fn = lambda b: tiger_eval_collate(b, codebook_size, sem_id_dim, max_history_tokens)
        eval_loader = DataLoader(list(range(len(test_ds.samples))), batch_size=batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([test_ds.samples[i] for i in idxs]))
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            for batch in tqdm(eval_loader, desc=f'E7 λ={lam_name}'):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                B_cur = input_ids.size(0)
                batch_history_raw_sids = []
                for meta in batch['meta']:
                    uid_str = str(meta['user_id'])
                    batch_history_raw_sids.append(history_sids_map.get(uid_str, set()))
                if lam == 0.0:
                    lp = None
                else:
                    lp = HistorySuppressLogitProcessor(batch_history_raw_sids=batch_history_raw_sids, lambda_val=lam, batch_size=B_cur, num_beams=num_beams, sem_id_dim=sem_id_dim, codebook_size=codebook_size)
                preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=num_beams, logit_processor=combine(CATALOG_PROC, lp))
                preds = preds[:, 1:]
                preds = preds.reshape(B_cur, num_beams, sem_id_dim).cpu()
                for i, meta in enumerate(batch['meta']):
                    uid = meta['user_id']
                    rec_track_ids = sids_to_track_ids(preds[i], test_ds.codebooks, test_ds.track_id_list, codebook_size, sem_id_dim)
                    entry = {'rec_track_ids': rec_track_ids, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags']}
                    uid_str = str(uid)
                    if uid_str in sample_history_sets:
                        entry['user_history_set'] = sample_history_sets[uid_str]
                    predictions[uid] = entry
        metrics = compute_repeat_explore_metrics(predictions)
        results[f'lambda_{lam_name}'] = metrics
        logger.info(f"  λ={lam_name}: Recall@10={metrics.get('Recall@10', float('nan')):.4f}  NDCG@10={metrics.get('NDCG@10', float('nan')):.4f}  Recall^Rep@10={metrics.get('Recall^Rep@10', float('nan')):.4f}  Recall^Exp@10={metrics.get('Recall^Exp@10', float('nan')):.6f}  NDCG^Exp@10={metrics.get('NDCG^Exp@10', float('nan')):.6f}  RepRatio_pred={metrics.get('RepRatio_pred', float('nan')):.4f}  RepRatio_truth={metrics.get('RepRatio_truth', float('nan')):.4f}  RepBias={metrics.get('RepBias', float('nan')):.4f}")
    return results

def print_summary_table(all_results: dict):
    KEYS = ['Recall@10', 'NDCG@10', 'Recall^Rep@10', 'NDCG^Rep@10', 'Recall^Exp@10', 'NDCG^Exp@10', 'RepRatio_pred', 'RepRatio_truth', 'RepBias']
    WIDTH = 13
    print('\n' + '=' * (27 + WIDTH * len(KEYS)))
    print('TIGER REPEAT BIAS ABLATION RESULTS')
    print('=' * (27 + WIDTH * len(KEYS)))
    for exp_name, exp_results in all_results.items():
        if not isinstance(exp_results, dict):
            continue
        if exp_name in ('E3', 'E4'):
            print(f'\n[{exp_name}]')
            print(json.dumps(exp_results, indent=2))
            continue
        print(f'\n[{exp_name}]')
        header = f"  {'Config':<23}" + ''.join((f'{k:>{WIDTH}}' for k in KEYS))
        print(header)
        print('  ' + '-' * (len(header) - 2))
        for config_name, metrics in exp_results.items():
            if not isinstance(metrics, dict):
                continue
            row = f'  {config_name:<23}'
            for k in KEYS:
                v = metrics.get(k, float('nan'))
                row += f'{v:>{WIDTH}.4f}' if isinstance(v, float) else f'{str(v):>{WIDTH}}'
            print(row)
    print('=' * (27 + WIDTH * len(KEYS)))

def main():
    args = parse_args()
    experiments_to_run = [e.strip().upper() for e in args.experiments.split(',')]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')
    checkpoint_path = str(ROOT / args.checkpoint)
    processed_dir = str(ROOT / args.processed_dir)
    test_ds, sample_history_sets = load_dataset(processed_dir, fast=args.fast)
    model = load_model(checkpoint_path, device)
    global CATALOG_PROC
    if not args.unconstrained:
        CATALOG_PROC = build_catalog_processor(test_ds.sid_index, processed_dir, DEFAULT_DATASET_CONFIG['min_sessions'], device)
    needs_history_sids = any((e in experiments_to_run for e in ('E3', 'E7')))
    history_sids_map = build_history_sids_map(test_ds) if needs_history_sids else {}
    all_results = {}
    if 'E1' in experiments_to_run:
        all_results['E1'] = run_E1(model, test_ds, sample_history_sets, device, args.batch_size)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if 'E2' in experiments_to_run:
        all_results['E2'] = run_E2(model, test_ds, sample_history_sets, device, args.batch_size)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if 'E3' in experiments_to_run:
        all_results['E3'] = run_E3(model, test_ds, sample_history_sets, history_sids_map, device, args.batch_size)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if 'E4' in experiments_to_run:
        all_results['E4'] = run_E4(model, test_ds, history_sids_map, device, args.batch_size, args.n_sample)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if 'E7' in experiments_to_run:
        e7_lambdas = None
        if args.lambdas:
            e7_lambdas = [float('inf') if v.strip().lower() == 'inf' else float(v.strip()) for v in args.lambdas.split(',')]
        all_results['E7'] = run_E7(model, test_ds, sample_history_sets, history_sids_map, device, args.batch_size, lambdas=e7_lambdas)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    results_path = out_dir / 'tiger_ablation_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f'Results saved → {results_path}')
    print_summary_table(all_results)
if __name__ == '__main__':
    main()
