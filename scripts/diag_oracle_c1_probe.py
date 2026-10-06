import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.decode.trie_constrained import build_global_sid_trie
from genrec.decode.oracle_c1_trie import OracleC1TrieLogitProcessor
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, TOP_K, decode_explore_beam, load_model, load_test_dataset
from analysis.lib.precompute import build_user_index
from analysis.lib.depth import compute_depth
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
HIT_KS = (1, 3, 5, 10)

def _leak_free_rep_ratio(uidx: dict) -> float:
    b = uidx['boundary_idx']
    total = repeats = 0
    for occ in uidx['track_occurrences'].values():
        cnt = sum((1 for o in occ if o < b))
        if cnt > 0:
            total += cnt
            repeats += cnt - 1
    return repeats / total if total else 0.0

def _group(rr: float) -> str:
    if rr > 0.8:
        return 'heavy'
    if rr < 0.4:
        return 'explorer'
    return 'balanced'

def build_probe_instances(test_ds, user_index: dict, whitelist: Optional[set]):
    probes: List[dict] = []
    sample_registry: Dict[str, dict] = {}
    n_test = test_ds.n_test_sessions
    for s in test_ds.samples:
        base_uid = int(str(s['user_id']).split('@')[0])
        if whitelist is not None and base_uid not in whitelist:
            continue
        uidx = user_index.get(base_uid)
        if uidx is None:
            continue
        sess_i = int(str(s['user_id']).split('@')[1])
        target_idx = uidx['n_sessions'] - n_test + sess_i
        grp = _group(_leak_free_rep_ratio(uidx))
        sample_registry[s['user_id']] = {'target_track_ids': s['target_track_ids'], 'is_repeat_flags': s['is_repeat_flags'], 'user_history_set': s['user_history_set']}
        for tid, sid, is_rep in zip(s['target_track_ids'], s['target_sids'], s['is_repeat_flags']):
            if is_rep:
                continue
            sid_t = tuple((int(c) for c in sid))
            probes.append({'history_flat': s['history_flat'], 'history_track_ids': s.get('history_track_ids', []), 'user_history_set': s['user_history_set'], 'forced_c1': int(sid_t[0]), 'target_track_id': tid, 'target_sid': sid_t, 'base_uid': base_uid, 'sample_id': s['user_id'], 'sess_i': sess_i, 'depth': compute_depth(sid_t, target_idx, uidx['first_seen_c1'], uidx['first_seen_c1c2'], uidx['first_seen_c1c3'], uidx['first_seen_full']), 'group': grp})
    return (probes, sample_registry)

def _c1_to_full_sids(sid_to_track_ids_map: dict) -> Dict[int, list]:
    out: Dict[int, list] = defaultdict(list)
    for sid_t in sid_to_track_ids_map:
        out[sid_t[0]].append(sid_t)
    return out

def run_recall_probe(model, probes, prefix_to_next, sid_to_track_ids_map, beam_explore, batch_size, device, force=True):
    c1_to_sids = _c1_to_full_sids(sid_to_track_ids_map)
    nonhist_cache: Dict[tuple, int] = {}

    def collate(idxs):
        return tiger_eval_collate([probes[i] for i in idxs], CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
    loader = DataLoader(list(range(len(probes))), batch_size=batch_size, shuffle=False, collate_fn=collate)
    records: List[dict] = []
    lists_by_sample: Dict[str, list] = defaultdict(list)
    tot = {'trie_miss': 0, 'fallback': 0, 'forced': 0, 'beam_rows': 0}
    with torch.no_grad():
        for batch in tqdm(loader, desc=f'recall force={force} beam={beam_explore}', mininterval=30, maxinterval=120):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B = input_ids.size(0)
            metas = batch['meta']
            history_sets = [m['user_history_set'] for m in metas]
            forced = [m['forced_c1'] for m in metas] if force else [None] * B
            proc = OracleC1TrieLogitProcessor(prefix_to_next, sid_to_track_ids_map, history_sets, batch_size=B, num_beams=beam_explore, sem_id_dim=SEM_ID_DIM, codebook_size=CODEBOOK_SIZE, batch_forced_c1=forced)
            preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=beam_explore, logit_processor=proc)
            preds = preds[:, 1:].reshape(B, beam_explore, SEM_ID_DIM).cpu()
            lists = decode_explore_beam(preds, sid_to_track_ids_map, TOP_K)
            tot['trie_miss'] += proc.trie_miss_count
            tot['fallback'] += proc.all_history_fallback_count
            tot['forced'] += proc.forced_step0_count
            tot['beam_rows'] += B * beam_explore
            for i, m in enumerate(metas):
                rec_list = lists[i]
                lists_by_sample[m['sample_id']].append(rec_list)
                sid_t = m['target_sid']
                cand = set(sid_to_track_ids_map.get(sid_t, [])) | {m['target_track_id']}
                rank = next((pos + 1 for pos, t in enumerate(rec_list) if t in cand), None)
                hset = m['user_history_set']
                ck = (m['forced_c1'], m['sample_id'])
                if ck not in nonhist_cache:
                    nonhist_cache[ck] = sum((1 for s in c1_to_sids.get(m['forced_c1'], []) if not all((t in hset for t in sid_to_track_ids_map[s]))))
                records.append({'sample_id': m['sample_id'], 'base_uid': m['base_uid'], 'forced_c1': m['forced_c1'], 'target_track_id': m['target_track_id'], 'depth': m['depth'], 'group': m['group'], 'list_len': len(rec_list), 'rank': rank, **{f'hit@{k}': int(rank is not None and rank <= k) for k in HIT_KS}, 'n_non_history_leaves_in_c1': nonhist_cache[ck]})
    gen_stats = {'trie_miss_count': tot['trie_miss'], 'all_history_fallback_count': tot['fallback'], 'forced_step0_count': tot['forced'], 'beam_rows': tot['beam_rows'], 'all_history_fallback_rate': tot['fallback'] / tot['beam_rows'] if tot['beam_rows'] else None, 'trie_miss_rate': tot['trie_miss'] / tot['beam_rows'] if tot['beam_rows'] else None}
    return (records, dict(lists_by_sample), gen_stats)

def _per_user_oracle_recall_exp(lists_by_sample, sample_registry) -> dict:
    predictions = {}
    for sid, plists in lists_by_sample.items():
        merged: List[str] = []
        seen = set()
        maxlen = max((len(x) for x in plists), default=0)
        for rank in range(maxlen):
            for pl in plists:
                if rank < len(pl):
                    t = pl[rank]
                    if t is not None and t not in seen:
                        seen.add(t)
                        merged.append(t)
            if len(merged) >= TOP_K:
                break
        reg = sample_registry[sid]
        predictions[sid] = {'rec_track_ids': merged[:TOP_K], 'target_track_ids': reg['target_track_ids'], 'is_repeat_flags': reg['is_repeat_flags'], 'user_history_set': reg['user_history_set']}
    m = compute_repeat_explore_metrics(predictions)
    return {k: v for k, v in m.items() if not str(k).startswith('per_user')}

def aggregate_recall(records, lists_by_sample, sample_registry, gen_stats) -> dict:
    arr = {k: np.array([r[f'hit@{k}'] for r in records], dtype=float) for k in HIT_KS}
    depth_bin = np.array(['depth0' if r['depth'] == 0 else 'depth1+' for r in records])
    groups = np.array([r['group'] for r in records])
    llen = np.array([r['list_len'] for r in records])
    nleaf = np.array([r['n_non_history_leaves_in_c1'] for r in records])
    return {'n_probes': len(records), 'n_samples': len(lists_by_sample), 'pooled_hit@k': {f'@{k}': float(arr[k].mean()) for k in HIT_KS}, 'pooled_hit@10_by_depth_bin': {b: float(arr[10][depth_bin == b].mean()) if (depth_bin == b).any() else None for b in ('depth0', 'depth1+')}, 'pooled_hit@10_by_group': {g: float(arr[10][groups == g].mean()) if (groups == g).any() else None for g in ('heavy', 'balanced', 'explorer')}, 'per_user_oracle_recall_exp': _per_user_oracle_recall_exp(lists_by_sample, sample_registry), 'list_len_lt10_frac': float((llen < TOP_K).mean()), 'n_non_history_leaves_in_c1_deciles': [float(x) for x in np.percentile(nleaf, np.arange(0, 101, 10))], 'gen_stats': gen_stats, 'note': 'pooled_hit@k is per exploration target; per_user_oracle_recall_exp is computed per user.'}

def run_entropy_probe(model, probes, sid_index, batch_size, device):

    def collate(idxs):
        return tiger_eval_collate([probes[i] for i in idxs], CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
    loader = DataLoader(list(range(len(probes))), batch_size=batch_size, shuffle=False, collate_fn=collate)
    step_hist_mass = [[] for _ in range(SEM_ID_DIM)]
    step_entropy = [[] for _ in range(SEM_ID_DIM)]
    final_leaf_non_history = []
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(loader, desc='entropy', mininterval=30, maxinterval=120):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            B = input_ids.size(0)
            metas = batch['meta']
            hist_codes = []
            for m in metas:
                per_pos = [set() for _ in range(SEM_ID_DIM)]
                for tid in m['history_track_ids']:
                    sid = sid_index.get(tid)
                    if sid is None:
                        continue
                    for j in range(SEM_ID_DIM):
                        per_pos[j].add(int(sid[j]))
                hist_codes.append(per_pos)
            dec = torch.zeros((B, 1), dtype=torch.long, device=device)
            chosen = np.zeros((B, SEM_ID_DIM), dtype=np.int64)
            for step in range(SEM_ID_DIM):
                out = model.model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=dec)
                probs = F.softmax(out.logits[:, -1, :].float(), dim=-1)
                lo = step * CODEBOOK_SIZE + 1
                sl = probs[:, lo:lo + CODEBOOK_SIZE]
                sl_norm = sl / sl.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ent = -(sl_norm * sl_norm.clamp_min(1e-12).log()).sum(dim=-1)
                for b in range(B):
                    hc = hist_codes[b][step]
                    hm = float(sum((probs[b, c + lo].item() for c in hc))) if hc else 0.0
                    step_hist_mass[step].append(hm)
                    step_entropy[step].append(float(ent[b].item()))
                if step == 0:
                    nxt = np.array([m['forced_c1'] for m in metas], dtype=np.int64)
                else:
                    nxt = sl.argmax(dim=-1).cpu().numpy()
                chosen[:, step] = nxt
                dec = torch.cat([dec, torch.tensor((nxt + lo).reshape(B, 1), dtype=torch.long, device=device)], dim=-1)
            for b, m in enumerate(metas):
                full = tuple((int(x) for x in chosen[b]))
                hist_full = {tuple((int(c) for c in sid_index[tid])) for tid in m['history_track_ids'] if tid in sid_index}
                final_leaf_non_history.append(int(full not in hist_full))
    return {'per_step': [{'step': f'c{j + 1}', 'history_mass_mean': float(np.mean(step_hist_mass[j])), 'entropy_mean': float(np.mean(step_entropy[j]))} for j in range(SEM_ID_DIM)], 'greedy_final_leaf_non_history_frac': float(np.mean(final_leaf_non_history)), 'n_probes': len(final_leaf_non_history), 'e4_reference': {'history_mass': {'c1': 0.8747, 'c2': 0.9408, 'c3': 0.9933, 'c4': 0.9936}, 'entropy': {'c1': 4.296, 'c2': 2.509, 'c3': 0.172, 'c4': 0.009}}, 'note': 'step 0 selects forced_c1; steps 1-3 take the argmax over the 256-code slice.'}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--explore_checkpoint', default=None)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--mode', choices=['recall', 'entropy', 'both'], default='both')
    p.add_argument('--no_force', action='store_true')
    p.add_argument('--beam_explore', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--limit_users', type=int, default=None)
    p.add_argument('--out_dir', default='results/diag_oracle_c1/run')
    args = p.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_ds = load_test_dataset(str(ROOT / args.processed_dir))
    logger.info(f'Test samples: {len(test_ds.samples)}')
    assert int(test_ds.codebooks[:, 0].max()) < CODEBOOK_SIZE, 'c1 code out of range'
    whitelist = None
    if args.limit_users is not None:
        whitelist = set(sorted(test_ds._user_ids)[:args.limit_users])
        logger.info(f'limit_users: {len(whitelist)} base users')
    logger.info('Building user_index (fresh, leak-safe first_seen)...')
    user_index = build_user_index(test_ds)
    probes, sample_registry = build_probe_instances(test_ds, user_index, whitelist)
    logger.info(f'Probes (explore targets): {len(probes)} over {len(sample_registry)} samples')
    if not probes:
        raise SystemExit('no explore probes built')
    decode_model = load_model(str(ROOT / args.checkpoint), device)
    if args.explore_checkpoint:
        decode_model = load_model(str(ROOT / args.explore_checkpoint), device)
        logger.info(f'c2-c4 decode uses explore checkpoint: {args.explore_checkpoint}')
    prefix_to_next, sid_to_track_ids_map = build_global_sid_trie(test_ds.codebooks, test_ds.track_id_list, sem_id_dim=SEM_ID_DIM)
    logger.info(f'Trie: {len(prefix_to_next)} prefix nodes, {len(test_ds.track_id_list)} items')
    summary = {'checkpoint': args.checkpoint, 'explore_checkpoint': args.explore_checkpoint, 'force': not args.no_force, 'beam_explore': args.beam_explore, 'limit_users': args.limit_users, 'n_probes': len(probes), 'n_samples': len(sample_registry)}
    if args.mode in ('recall', 'both'):
        records, lists_by_sample, gen_stats = run_recall_probe(decode_model, probes, prefix_to_next, sid_to_track_ids_map, beam_explore=args.beam_explore, batch_size=args.batch_size, device=device, force=not args.no_force)
        agg = aggregate_recall(records, lists_by_sample, sample_registry, gen_stats)
        agg['config'] = summary
        with open(out_dir / 'probe_recall.json', 'w') as f:
            json.dump(agg, f, indent=2, ensure_ascii=False)
        logger.info('recall: pooled_hit@10=%.4f  per_user_oracle_recall_exp=%.4f  fallback_rate=%.3f  list_len<10=%.3f', agg['pooled_hit@k']['@10'], agg['per_user_oracle_recall_exp'].get('Recall^Exp@10', float('nan')), gen_stats['all_history_fallback_rate'] or 0.0, agg['list_len_lt10_frac'])
        logger.info('recall -> %s', out_dir / 'probe_recall.json')
    if args.mode in ('entropy', 'both'):
        ent = run_entropy_probe(decode_model, probes, test_ds.sid_index, batch_size=args.batch_size, device=device)
        ent['config'] = summary
        with open(out_dir / 'probe_entropy.json', 'w') as f:
            json.dump(ent, f, indent=2, ensure_ascii=False)
        for row in ent['per_step']:
            logger.info('entropy %s: history_mass=%.4f entropy=%.4f', row['step'], row['history_mass_mean'], row['entropy_mean'])
        logger.info('entropy -> %s', out_dir / 'probe_entropy.json')
if __name__ == '__main__':
    main()
