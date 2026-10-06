import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.decode.trie_constrained import build_global_sid_trie, sid_to_track_id, ValidSIDTrieLogitProcessor
from genrec.models.tiger import Tiger
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from genrec.trainers.music4all_tiger_trainer import sids_to_track_ids, tiger_eval_collate
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
TOP_K = 10
DEFAULT_MODEL_CONFIG = {'num_layers': 4, 'num_decoder_layers': 4, 'd_model': 128, 'd_ff': 1024, 'num_heads': 6, 'd_kv': 64, 'dropout_rate': 0.1, 'vocab_size': 1025, 'pad_token_id': 0, 'eos_token_id': 0, 'feed_forward_proj': 'relu', 'sem_id_dim': 4}
CODEBOOK_SIZE = 256
SEM_ID_DIM = 4
MAX_HISTORY_TOKENS = 800

def load_model(checkpoint_path: str, device: torch.device) -> Tiger:
    model = Tiger(DEFAULT_MODEL_CONFIG).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    logger.info(f'Loaded checkpoint: {checkpoint_path}')
    return model

def load_test_dataset(processed_dir: str, fast: bool=False) -> Music4AllTIGERDataset:
    return Music4AllTIGERDataset(root=processed_dir, sid_type='content', train_test_split='test', l_history=20, k_target=10, min_sessions=50, fast=fast, n_test_sessions=10, n_valid_sessions=5, train_step=5)

def decode_explore_beam(preds: torch.Tensor, sid_to_track_ids_map: dict, top_k: int=TOP_K) -> List[List[str]]:
    B, beam, dim = preds.shape
    out = []
    for i in range(B):
        seen = set()
        tids: List[str] = []
        for k in range(beam):
            raw = tuple((int(preds[i, k, j]) - j * CODEBOOK_SIZE - 1 for j in range(dim)))
            if raw in seen:
                continue
            seen.add(raw)
            tid = sid_to_track_id(raw, sid_to_track_ids_map)
            if tid is not None:
                tids.append(tid)
            if len(tids) >= top_k:
                break
        out.append(tids)
    return out

def generate_lists(model: Tiger, test_ds: Music4AllTIGERDataset, prefix_to_next: dict, sid_to_track_ids_map: dict, beam_repeat: int, beam_explore: int, device: torch.device, batch_size: int=32, explore_model: Optional[Tiger]=None) -> Tuple[Dict[str, List[Optional[str]]], Dict[str, List[str]], Dict[str, dict], dict]:
    exp_model = explore_model if explore_model is not None else model
    collate_fn = lambda b: tiger_eval_collate(b, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
    eval_loader = DataLoader(list(range(len(test_ds.samples))), batch_size=batch_size, shuffle=False, collate_fn=lambda idxs: collate_fn([test_ds.samples[i] for i in idxs]))
    repeat_lists: Dict[str, List[Optional[str]]] = {}
    explore_lists: Dict[str, List[str]] = {}
    metas: Dict[str, dict] = {}
    t0 = time.time()
    n_batches = 0
    total_trie_miss = 0
    total_all_history_fallback = 0
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc=f'generate beam_rep={beam_repeat} beam_exp={beam_explore}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B_cur = input_ids.size(0)
            rep_preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=beam_repeat)
            rep_preds = rep_preds[:, 1:].reshape(B_cur, beam_repeat, SEM_ID_DIM).cpu()
            history_sets = [meta['user_history_set'] for meta in batch['meta']]
            proc = ValidSIDTrieLogitProcessor(prefix_to_next, sid_to_track_ids_map, history_sets, batch_size=B_cur, num_beams=beam_explore, sem_id_dim=SEM_ID_DIM, codebook_size=CODEBOOK_SIZE)
            exp_preds = exp_model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=beam_explore, logit_processor=proc)
            exp_preds = exp_preds[:, 1:].reshape(B_cur, beam_explore, SEM_ID_DIM).cpu()
            exp_lists = decode_explore_beam(exp_preds, sid_to_track_ids_map, TOP_K)
            total_trie_miss += proc.trie_miss_count
            total_all_history_fallback += proc.all_history_fallback_count
            for i, meta in enumerate(batch['meta']):
                uid = meta['user_id']
                repeat_lists[uid] = sids_to_track_ids(rep_preds[i], test_ds.codebooks, test_ds.track_id_list, CODEBOOK_SIZE, SEM_ID_DIM)
                explore_lists[uid] = exp_lists[i]
                metas[uid] = meta
            n_batches += 1
    elapsed = time.time() - t0
    timing = {'n_batches': n_batches, 'elapsed_sec': elapsed, 'batches_per_sec': n_batches / elapsed if elapsed > 0 else None, 'trie_miss_count': total_trie_miss, 'all_history_fallback_count': total_all_history_fallback}
    return (repeat_lists, explore_lists, metas, timing)

def merge_quota(repeat_list: List[Optional[str]], explore_list: List[str], k_rep: int, top_k: int=TOP_K) -> List[Optional[str]]:
    rec: List[str] = [tid for tid in repeat_list[:k_rep] if tid is not None]
    need = top_k - len(rec)
    for tid in explore_list:
        if need <= 0:
            break
        if tid in rec:
            continue
        rec.append(tid)
        need -= 1
    if need > 0:
        for tid in repeat_list[k_rep:]:
            if need <= 0:
                break
            if tid is None or tid in rec:
                continue
            rec.append(tid)
            need -= 1
    while len(rec) < top_k:
        rec.append(None)
    return rec[:top_k]

def evaluate_condition(repeat_lists: Dict[str, List[Optional[str]]], explore_lists: Dict[str, List[str]], metas: Dict[str, dict], k_rep: int) -> dict:
    predictions = {}
    slot_stats = {'repeat_slot_hit_rep': 0, 'repeat_slot_hit_exp': 0, 'repeat_slot_miss': 0, 'explore_slot_hit_rep': 0, 'explore_slot_hit_exp': 0, 'explore_slot_miss': 0}
    for uid, meta in metas.items():
        merged = merge_quota(repeat_lists[uid], explore_lists[uid], k_rep)
        predictions[uid] = {'rec_track_ids': merged, 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags'], 'user_history_set': meta['user_history_set']}
        target_set = set(meta['target_track_ids'])
        rep_target_set = {tid for tid, f in zip(meta['target_track_ids'], meta['is_repeat_flags']) if f}
        exp_target_set = target_set - rep_target_set
        for pos, tid in enumerate(merged):
            origin = 'repeat_slot' if pos < k_rep else 'explore_slot'
            if tid is None:
                slot_stats[f'{origin}_miss'] += 1
            elif tid in rep_target_set:
                slot_stats[f'{origin}_hit_rep'] += 1
            elif tid in exp_target_set:
                slot_stats[f'{origin}_hit_exp'] += 1
            else:
                slot_stats[f'{origin}_miss'] += 1
    metrics = compute_repeat_explore_metrics(predictions)
    metrics = {k: v for k, v in metrics.items() if not str(k).startswith('per_user')}
    metrics['slot_stats'] = slot_stats
    metrics['k_rep'] = k_rep
    return metrics

def recall_rep_at_k_pure(repeat_lists: Dict[str, List[Optional[str]]], metas: Dict[str, dict], k: int) -> float:
    vals = []
    for uid, meta in metas.items():
        rep_targets = [tid for tid, f in zip(meta['target_track_ids'], meta['is_repeat_flags']) if f]
        if not rep_targets:
            continue
        rec_set = set((t for t in repeat_lists[uid][:k] if t is not None))
        vals.append(len(rec_set & set(rep_targets)) / min(len(rep_targets), k))
    return float(np.mean(vals)) if vals else 0.0

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--explore_checkpoint', default=None)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--beam_repeat', type=int, default=20)
    p.add_argument('--beam_explore_list', default='20,50')
    p.add_argument('--k_rep_list', default='0,4,5,6,7,8,10')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--out_dir', default='results/staged_mitigation')
    p.add_argument('--fast', action='store_true')
    args = p.parse_args()
    beam_explore_list = [int(x) for x in args.beam_explore_list.split(',')]
    k_rep_list = [int(x) for x in args.k_rep_list.split(',')]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(str(ROOT / args.checkpoint), device)
    explore_model = None
    if args.explore_checkpoint is not None:
        explore_model = load_model(str(ROOT / args.explore_checkpoint), device)
    test_ds = load_test_dataset(str(ROOT / args.processed_dir), fast=args.fast)
    logger.info(f'Test samples: {len(test_ds.samples)}')
    prefix_to_next, sid_to_track_ids_map = build_global_sid_trie(test_ds.codebooks, test_ds.track_id_list, sem_id_dim=SEM_ID_DIM)
    logger.info(f'Trie built: {len(prefix_to_next)} prefix nodes, {len(test_ds.track_id_list)} items')
    all_results = []
    for beam_explore in beam_explore_list:
        repeat_lists, explore_lists, metas, timing = generate_lists(model, test_ds, prefix_to_next, sid_to_track_ids_map, beam_repeat=args.beam_repeat, beam_explore=beam_explore, device=device, batch_size=args.batch_size, explore_model=explore_model)
        logger.info(f'beam_repeat={args.beam_repeat} beam_explore={beam_explore} generation done: {timing}')
        for k_rep in k_rep_list:
            metrics = evaluate_condition(repeat_lists, explore_lists, metas, k_rep)
            metrics['beam_repeat'] = args.beam_repeat
            metrics['beam_explore'] = beam_explore
            metrics['recall_rep_at_krep_pure'] = recall_rep_at_k_pure(repeat_lists, metas, k_rep) if k_rep > 0 else None
            metrics['timing'] = timing
            all_results.append(metrics)
            logger.info(f"  k_rep={k_rep}: Recall@10={metrics.get('Recall@10'):.4f} Recall^Exp@10={metrics.get('Recall^Exp@10'):.4f} RepBias={metrics.get('RepBias'):.4f}")
    out_path = out_dir / 's1_results.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    logger.info(f'Saved -> {out_path}')
if __name__ == '__main__':
    main()
