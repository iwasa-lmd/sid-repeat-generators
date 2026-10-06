import argparse
import json
import logging
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed/yambda')
    p.add_argument('--n_codebook', type=int, default=32)
    p.add_argument('--codebook_size', type=int, default=256)
    p.add_argument('--pca_dim', type=int, default=0)
    p.add_argument('--num_threads', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    processed_dir = ROOT / args.processed_dir
    out_path = processed_dir / 'index_rpg.json'
    if out_path.exists() and (not args.force):
        logger.info(f'{out_path} exists, skipping (use --force to recompute)')
        return
    from genrec.data.amazon_rpg import _generate_opq_semantic_ids
    logger.info('Loading CLMR content features ...')
    features = torch.load(processed_dir / 'yambda_clmr_features.pt', weights_only=False)
    with open(processed_dir / 'yambda_clmr_item_ids.json') as f:
        track_ids = json.load(f)
    assert features.shape[0] == len(track_ids), f'features/track_ids count mismatch: {features.shape[0]} vs {len(track_ids)}'
    sent_embs = features.numpy().astype(np.float32) if hasattr(features, 'numpy') else np.asarray(features, dtype=np.float32)
    n_items = sent_embs.shape[0]
    logger.info(f'features: {sent_embs.shape}')
    np.random.seed(args.seed)
    train_mask = np.ones(n_items, dtype=bool)
    logger.info(f'Generating OPQ semantic IDs: n_codebook={args.n_codebook}, codebook_size={args.codebook_size}, pca_dim={args.pca_dim}')
    pq_codes = _generate_opq_semantic_ids(sent_embs=sent_embs, train_mask=train_mask, n_codebook=args.n_codebook, codebook_size=args.codebook_size, pca_dim=args.pca_dim, use_gpu=False, num_threads=args.num_threads)
    assert pq_codes.shape == (n_items, args.n_codebook), pq_codes.shape
    sid_index = {tid: [int(c) for c in pq_codes[i]] for i, tid in enumerate(track_ids)}
    with open(out_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved index_rpg.json -> {out_path} ({len(sid_index):,} items)')
    for level in range(args.n_codebook):
        used = len(set((codes[level] for codes in sid_index.values())))
        if level < 4 or level >= args.n_codebook - 2:
            logger.info(f'  Codebook {level} usage: {used}/{args.codebook_size} ({100 * used / args.codebook_size:.1f}%)')
    all_codes_str = [tuple(v) for v in sid_index.values()]
    n_unique = len(set(all_codes_str))
    logger.info(f'Collision rate: {(len(all_codes_str) - n_unique) / len(all_codes_str):.4f} ({n_unique:,} unique / {len(all_codes_str):,} items)')
if __name__ == '__main__':
    main()
