import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.decode.trie_constrained import build_global_sid_trie
from genrec.decode.oracle_c1_trie import OracleC1TrieLogitProcessor
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, TOP_K, decode_explore_beam, load_model
from analysis.lib.precompute import build_user_index
from analysis.lib.depth import compute_depth
from analysis.lib import c1_features as cf
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
N_C1 = 256
HIT_KS = (1, 3, 5, 10)
SEED = 42
OUT_DEFAULT = 'results/diag_c1_reranker'

def _ds(split: str, processed_dir: str) -> Music4AllTIGERDataset:
    return Music4AllTIGERDataset(root=processed_dir, sid_type='content', train_test_split=split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)

def cmd_dump_c1_softmax(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = _ds(args.split, args.processed_dir)
    model = load_model(str(ROOT / args.checkpoint), device)
    logger.info(f'{args.split}: {len(ds.samples)} samples')

    def collate(idxs):
        return tiger_eval_collate([ds.samples[i] for i in idxs], CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
    loader = DataLoader(list(range(len(ds.samples))), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    sample_ids: List[str] = []
    rows: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(loader, desc=f'c1-softmax {args.split}', mininterval=30):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            dec = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=device)
            out = model.model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=dec)
            probs = F.softmax(out.logits[:, -1, :].float(), dim=-1)
            c1 = probs[:, 1:1 + N_C1].cpu().numpy().astype(np.float32)
            for m, r in zip(batch['meta'], c1):
                sample_ids.append(str(m['user_id']))
                rows.append(np.array(r))
    out_path = ROOT / args.out_dir / f'c1_softmax_{args.split}.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, sample_ids=np.array(sample_ids), softmax=np.stack(rows, axis=0))
    logger.info(f'saved {len(rows)} rows -> {out_path}')
    if args.split == 'test':
        ui = build_user_index(ds)
        hm = []
        sm = {sid: rows[i] for i, sid in enumerate(sample_ids)}
        for s in ds.samples:
            uid = int(str(s['user_id']).split('@')[0])
            u = ui.get(uid)
            if u is None or str(s['user_id']) not in sm:
                continue
            r = sm[str(s['user_id'])]
            hm.append(float(sum((r[c] for c in u['first_seen_c1'] if 0 <= c < N_C1))))
        logger.info(f'cross-check history_mass mean = {np.mean(hm):.4f} (E4: 0.8747)')

def _load_globals(ds, use_actr: bool, use_cf: bool=False, cf_source: str='sasrec'):
    from analysis.lib.precompute import compute_track_playcounts
    playcounts = compute_track_playcounts('processed')
    pop = cf.pop_c1_vector(ds.codebooks, ds.track_id_list, playcounts)
    pop_log = np.log1p(pop)
    pop_rank = cf._rank_desc(pop)
    with open(ROOT / 'processed/neighbor_table_content_m20.json') as f:
        nbr_table = json.load(f)
    cf_nbr_table = None
    if use_cf:
        cf_path = ROOT / f'processed/cf_neighbor_table_{cf_source}_m20.json'
        with open(cf_path) as f:
            cf_nbr_table = json.load(f)
        cov = sum((1 for t in ds.sid_index if t in cf_nbr_table)) / len(ds.sid_index)
        logger.info(f'CF neighbor table ({cf_source}): {len(cf_nbr_table)} entries, content-SID track coverage {cov:.3f}')
    track_ts = None
    if use_actr:
        with open(ROOT / 'processed/user_track_timestamps.pkl', 'rb') as f:
            track_ts = pickle.load(f)
    return dict(pop=pop, pop_log=pop_log, pop_rank=pop_rank, nbr_table=nbr_table, cf_nbr_table=cf_nbr_table, track_ts=track_ts)

def _sample_feature_matrix(sample, g, sid_index, use_actr: bool, softmax_row):
    hist = sample.get('history_track_ids', [])
    hcount, hfrac, hpresent = cf.history_c1_counts_vector(hist, sid_index)
    nbr = cf.neighbor_hist_c1(hist, g['nbr_table'], sid_index)
    nbr_rank = cf._rank_desc(nbr)
    if g.get('cf_nbr_table') is not None:
        cf_nbr = cf.neighbor_hist_c1(hist, g['cf_nbr_table'], sid_index)
        cf_nbr_rank = cf._rank_desc(cf_nbr)
    else:
        cf_nbr = cf_nbr_rank = None
    if use_actr:
        base_uid = int(str(sample['user_id']).split('@')[0])
        actr = cf.actr_c1_vector(hist, g['track_ts'].get(base_uid, {}), sid_index)
    else:
        actr = np.zeros(N_C1)
    actr_rank = cf._rank_desc(actr)
    us = cf.user_scalars(hist, sid_index)
    return cf.build_feature_matrix(softmax_row, g['pop'], g['pop_log'], g['pop_rank'], hcount, hfrac, hpresent, nbr, nbr_rank, actr, actr_rank, us, cf_nbr_vec=cf_nbr, cf_nbr_rank=cf_nbr_rank)

def build_target_rows(split, args, need_depth=True):
    ds = _ds(split, args.processed_dir)
    g = _load_globals(ds, args.use_actr, getattr(args, 'use_cf', False), getattr(args, 'cf_source', 'sasrec'))
    npz = np.load(ROOT / OUT_DEFAULT / f'c1_softmax_{split}.npz', allow_pickle=True)
    _softmax = np.ascontiguousarray(npz['softmax'])
    sm = {str(s): _softmax[i] for i, s in enumerate(npz['sample_ids'])}
    del npz
    ui = build_user_index(ds) if need_depth else {}
    n_test = ds.n_test_sessions
    n_all = n_test + ds.n_valid_sessions
    samples = ds.samples
    limit = getattr(args, 'limit_samples', None)
    if limit:
        keep = set(sorted(ds._user_ids)[:limit])
        samples = [s for s in samples if int(str(s['user_id']).split('@')[0]) in keep]
        logger.info(f'{split}: limit_samples -> {len(samples)} samples from {limit} users')
    rows = []
    x_cache: Dict[str, np.ndarray] = {}
    for s in tqdm(samples, desc=f'features {split}', mininterval=30):
        sid = str(s['user_id'])
        if sid not in sm:
            continue
        if sid not in x_cache:
            x_cache[sid] = _sample_feature_matrix(s, g, ds.sid_index, args.use_actr, sm[sid])
        X = x_cache[sid]
        base_uid = int(sid.split('@')[0])
        sess_i = int(sid.split('@')[1])
        u = ui.get(base_uid) if need_depth else None
        for tid, tsid, is_rep in zip(s['target_track_ids'], s['target_sids'], s['is_repeat_flags']):
            if is_rep:
                continue
            tsid = tuple((int(c) for c in tsid))
            depth = None
            if u is not None:
                tgt_idx = u['n_sessions'] - (n_all if split == 'valid' else n_test) + sess_i
                depth = compute_depth(tsid, tgt_idx, u['first_seen_c1'], u['first_seen_c1c2'], u['first_seen_c1c3'], u['first_seen_full'])
            rows.append({'sample_id': sid, 'base_uid': base_uid, 'true_c1': int(tsid[0]), 'X': X, 'depth': depth})
    logger.info(f'{split}: {len(rows)} explore-target rows, {len(x_cache)} samples')
    return (rows, ds)

def _make_fit_table(rows, neg_per_pos):
    rng = np.random.default_rng(SEED)
    Xs, ys, grp = ([], [], [])
    all_c1 = np.arange(N_C1)
    for r in rows:
        X = r['X']
        pos = r['true_c1']
        tiger_prob = X[:, 0]
        hard = [c for c in np.argsort(-tiger_prob) if c != pos][:10]
        pool = [c for c in all_c1 if c != pos and c not in hard]
        n_rand = max(0, neg_per_pos - len(hard))
        rand = rng.choice(pool, size=min(n_rand, len(pool)), replace=False).tolist()
        negs = hard + rand
        idx = [pos] + negs
        Xs.append(X[idx])
        ys.append(np.array([1] + [0] * len(negs)))
        grp.append(len(idx))
    return (np.vstack(Xs), np.concatenate(ys), np.array(grp))

def cmd_fit(args):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    rows, _ = build_target_rows('valid', args, need_depth=False)
    X, y, grp = _make_fit_table(rows, args.neg_per_pos)
    logger.info(f'fit table: X={X.shape}, pos_rate={y.mean():.4f}, groups={len(grp)}')
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model in ('logreg', 'both'):
        clf = LogisticRegression(max_iter=1000, class_weight='balanced')
        clf.fit(Xs, y)
        coefs = dict(zip(cf.FEATURE_NAMES, clf.coef_[0].round(4).tolist()))
        logger.info(f'logreg coefs: {coefs}')
        with open(out_dir / 'model_logreg.pkl', 'wb') as f:
            pickle.dump({'model': clf, 'scaler': scaler, 'feat_names': cf.FEATURE_NAMES, 'kind': 'logreg', 'coefs': coefs}, f)
    if args.model in ('lgbm', 'both'):
        try:
            from lightgbm import LGBMRanker
            rk = LGBMRanker(objective='lambdarank', n_estimators=300, random_state=SEED)
            rk.fit(Xs, y, group=grp)
            imp = dict(zip(cf.FEATURE_NAMES, rk.feature_importances_.tolist()))
            logger.info(f'lgbm importances: {imp}')
            with open(out_dir / 'model_lgbm.pkl', 'wb') as f:
                pickle.dump({'model': rk, 'scaler': scaler, 'feat_names': cf.FEATURE_NAMES, 'kind': 'lgbm', 'importances': imp}, f)
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier
            gb = HistGradientBoostingClassifier(random_state=SEED)
            gb.fit(Xs, y)
            logger.info('lightgbm unavailable -> HistGradientBoostingClassifier fallback')
            with open(out_dir / 'model_lgbm.pkl', 'wb') as f:
                pickle.dump({'model': gb, 'scaler': scaler, 'feat_names': cf.FEATURE_NAMES, 'kind': 'hgb'}, f)
    logger.info(f'models -> {out_dir}')

def _load_model(out_dir: Path, which: str):
    if which == 'best':
        p = out_dir / 'model_lgbm.pkl'
        if not p.exists():
            p = out_dir / 'model_logreg.pkl'
    else:
        p = out_dir / f'model_{which}.pkl'
    with open(p, 'rb') as f:
        d = pickle.load(f)
    logger.info(f"loaded {p.name} ({d['kind']})")
    return d

def _score_all_c1(d, X):
    Xs = d['scaler'].transform(X)
    m = d['model']
    if d['kind'] == 'logreg' or d['kind'] == 'hgb':
        return m.predict_proba(Xs)[:, 1]
    return m.predict(Xs)

def _hit_at_k_from_rank(rank0: int) -> Dict[str, int]:
    return {f'@{k}': int(rank0 < k) for k in HIT_KS}

def cmd_eval_reranker(args):
    rows, _ = build_target_rows('test', args, need_depth=True)
    d = _load_model(ROOT / args.out_dir, args.model)
    rr_hits = {f'@{k}': [] for k in HIT_KS}
    raw_hits = {f'@{k}': [] for k in HIT_KS}
    rr_mrr, raw_mrr = ([], [])
    by_depth = {'depth0': {f'@{k}': [] for k in HIT_KS}, 'depth1+': {f'@{k}': [] for k in HIT_KS}}
    for r in tqdm(rows, desc='score', mininterval=30):
        X = r['X']
        s_rr = _score_all_c1(d, X)
        s_raw = X[:, 0]
        rr_rank = int(np.where(np.argsort(-s_rr, kind='stable') == r['true_c1'])[0][0])
        raw_rank = int(np.where(np.argsort(-s_raw, kind='stable') == r['true_c1'])[0][0])
        for k in HIT_KS:
            rr_hits[f'@{k}'].append(int(rr_rank < k))
            raw_hits[f'@{k}'].append(int(raw_rank < k))
        rr_mrr.append(1.0 / (rr_rank + 1))
        raw_mrr.append(1.0 / (raw_rank + 1))
        b = 'depth0' if r['depth'] == 0 else 'depth1+'
        for k in HIT_KS:
            by_depth[b][f'@{k}'].append(int(rr_rank < k))
    res = {'n_targets': len(rows), 'reranker_c1_hit@k': {k: float(np.mean(v)) for k, v in rr_hits.items()}, 'tiger_raw_c1_hit@k': {k: float(np.mean(v)) for k, v in raw_hits.items()}, 'delta_hit@k': {k: float(np.mean(rr_hits[k]) - np.mean(raw_hits[k])) for k in rr_hits}, 'reranker_mrr': float(np.mean(rr_mrr)), 'tiger_raw_mrr': float(np.mean(raw_mrr)), 'reranker_c1_hit@k_by_depth_bin': {b: {k: float(np.mean(v)) if v else None for k, v in by_depth[b].items()} for b in by_depth}, 'model_kind': d['kind'], 'use_actr': args.use_actr, 'use_cf': getattr(args, 'use_cf', False)}
    out = ROOT / args.out_dir / f"reranker_metrics_{d['kind']}.json"
    with open(out, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    logger.info('reranker c1-hit@10=%.4f vs raw %.4f (delta %+.4f) -> %s', res['reranker_c1_hit@k']['@10'], res['tiger_raw_c1_hit@k']['@10'], res['delta_hit@k']['@10'], out)

def cmd_eval_e2e(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows, ds = build_target_rows('test', args, need_depth=False)
    d = None if args.raw else _load_model(ROOT / args.out_dir, args.model)
    if args.raw:
        logger.info('--raw: ranking c1 by the raw TIGER posterior (tiger_c1_prob), no reranker')
    by_sample: Dict[str, dict] = {}
    for s in ds.samples:
        by_sample.setdefault(str(s['user_id']), {'history_flat': s['history_flat'], 'user_history_set': s['user_history_set'], 'target_track_ids': s['target_track_ids'], 'is_repeat_flags': s['is_repeat_flags'], 'topb': set()})
    b_list = [int(x) for x in args.b_list.split(',')]
    max_b = max(b_list)
    ranked_c1_by_sample: Dict[str, np.ndarray] = {}
    for r in tqdm(rows, desc='rank c1', mininterval=30):
        sid = r['sample_id']
        if sid not in ranked_c1_by_sample:
            score = r['X'][:, 0] if args.raw else _score_all_c1(d, r['X'])
            ranked_c1_by_sample[sid] = np.argsort(-score, kind='stable')
    prefix_to_next, sid_to_track_ids_map = build_global_sid_trie(ds.codebooks, ds.track_id_list, sem_id_dim=SEM_ID_DIM)
    model = load_model(str(ROOT / args.explore_checkpoint), device)
    results = {}
    for b in b_list:
        sids = [s for s in by_sample if s in ranked_c1_by_sample and (not all((f for f in by_sample[s]['is_repeat_flags'])))]
        probes = [{'history_flat': by_sample[s]['history_flat'], 'user_history_set': by_sample[s]['user_history_set'], 'forced_c1': set((int(c) for c in ranked_c1_by_sample[s][:b])), 'sample_id': s} for s in sids]

        def collate(idxs):
            return tiger_eval_collate([probes[i] for i in idxs], CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
        loader = DataLoader(list(range(len(probes))), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        lists_by_sample: Dict[str, list] = {}
        with torch.no_grad():
            for batch in tqdm(loader, desc=f'e2e b={b}', mininterval=30):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                B = input_ids.size(0)
                proc = OracleC1TrieLogitProcessor(prefix_to_next, sid_to_track_ids_map, [m['user_history_set'] for m in batch['meta']], batch_size=B, num_beams=args.beam_explore, sem_id_dim=SEM_ID_DIM, codebook_size=CODEBOOK_SIZE, batch_forced_c1=[m['forced_c1'] for m in batch['meta']])
                preds = model.generate(input_ids=input_ids, attention_mask=attention_mask, num_beams=args.beam_explore, logit_processor=proc)
                preds = preds[:, 1:].reshape(B, args.beam_explore, SEM_ID_DIM).cpu()
                lst = decode_explore_beam(preds, sid_to_track_ids_map, TOP_K)
                for m, l in zip(batch['meta'], lst):
                    lists_by_sample[m['sample_id']] = l
        predictions = {}
        for s, l in lists_by_sample.items():
            meta = by_sample[s]
            predictions[s] = {'rec_track_ids': l[:TOP_K], 'target_track_ids': meta['target_track_ids'], 'is_repeat_flags': meta['is_repeat_flags'], 'user_history_set': meta['user_history_set']}
        m = compute_repeat_explore_metrics(predictions)
        m = {k: v for k, v in m.items() if not str(k).startswith('per_user')}
        results[f'b={b}'] = m
        logger.info('e2e b=%d: Recall^Exp@10=%.4f Recall@10=%.4f RepBias=%.4f (n=%d)', b, m.get('Recall^Exp@10', float('nan')), m.get('Recall@10', float('nan')), m.get('RepBias', float('nan')), len(predictions))
    out = ROOT / args.out_dir / ('e2e_metrics_raw.json' if args.raw else f'e2e_metrics_{args.model}.json')
    with open(out, 'w') as f:
        json.dump({'results': results, 'b_list': b_list, 'raw_tiger_c1': args.raw, 'model': None if args.raw else args.model, 'explore_checkpoint': args.explore_checkpoint, 'beam_explore': args.beam_explore, 'note': 'Exploration-only list (no repeat quota).'}, f, indent=2, ensure_ascii=False)
    logger.info(f'e2e -> {out}')

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('dump-c1-softmax')
    p.add_argument('--split', choices=['test', 'valid'], required=True)
    p.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--out_dir', default=OUT_DEFAULT)
    p.set_defaults(func=cmd_dump_c1_softmax)
    p = sub.add_parser('fit')
    p.add_argument('--model', choices=['logreg', 'lgbm', 'both'], default='both')
    p.add_argument('--neg_per_pos', type=int, default=31)
    p.add_argument('--use_actr', action='store_true')
    p.add_argument('--use_cf', action='store_true')
    p.add_argument('--cf_source', choices=['sasrec', 'lightgcn'], default='sasrec')
    p.add_argument('--limit_samples', type=int, default=None)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--out_dir', default=OUT_DEFAULT)
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser('eval-reranker')
    p.add_argument('--model', choices=['logreg', 'lgbm', 'best'], default='best')
    p.add_argument('--use_actr', action='store_true')
    p.add_argument('--use_cf', action='store_true')
    p.add_argument('--cf_source', choices=['sasrec', 'lightgcn'], default='sasrec')
    p.add_argument('--limit_samples', type=int, default=None)
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--out_dir', default=OUT_DEFAULT)
    p.set_defaults(func=cmd_eval_reranker)
    p = sub.add_parser('eval-e2e')
    p.add_argument('--model', choices=['logreg', 'lgbm', 'best'], default='best')
    p.add_argument('--raw', action='store_true')
    p.add_argument('--explore_checkpoint', default='out/staged_mitigation_s2/lr3e-5/best_model.pt')
    p.add_argument('--b_list', default='1,5')
    p.add_argument('--beam_explore', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--use_actr', action='store_true')
    p.add_argument('--use_cf', action='store_true')
    p.add_argument('--cf_source', choices=['sasrec', 'lightgcn'], default='sasrec')
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--out_dir', default=OUT_DEFAULT)
    p.set_defaults(func=cmd_eval_e2e)
    args = ap.parse_args()
    args.func(args)
if __name__ == '__main__':
    main()
