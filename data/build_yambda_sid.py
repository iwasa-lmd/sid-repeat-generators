import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
EMBEDDINGS_PATH = ROOT / 'data/raw/datasets--yandex--yambda/snapshots/dd6f3a19eef5866e346c3270e098baa641a44948/embeddings.parquet'

def load_clmr_embeddings(sessions_path: Path, embeddings_path: Path, feat_cache: Path, ids_cache: Path, force: bool=False):
    if feat_cache.exists() and ids_cache.exists() and (not force):
        logger.info(f'  Loading cache: {feat_cache}')
        features = torch.load(feat_cache, weights_only=True)
        with open(ids_cache) as f:
            item_ids = json.load(f)
        return (features, item_ids)
    logger.info('Loading user_sessions.pkl ...')
    with open(sessions_path, 'rb') as f:
        user_sessions = pickle.load(f)
    session_items = set((int(tid) for sessions in user_sessions.values() for sess in sessions for tid in sess['track_ids']))
    logger.info(f'  Items in user_sessions: {len(session_items):,}')
    logger.info(f'Loading embeddings.parquet ({embeddings_path}) ...')
    import pyarrow.parquet as pq
    tbl = pq.read_table(embeddings_path)
    df = tbl.to_pandas()
    logger.info(f'  Total embeddings: {len(df):,}')
    df = df[df['item_id'].isin(session_items)].reset_index(drop=True)
    logger.info(f'  Filtered to session items: {len(df):,}')
    features = torch.tensor(np.stack(df['normalized_embed'].values), dtype=torch.float32)
    item_ids = [str(iid) for iid in df['item_id'].tolist()]
    feat_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, feat_cache)
    with open(ids_cache, 'w') as f:
        json.dump(item_ids, f)
    logger.info(f'  Saved feature cache: {feat_cache} ({features.shape})')
    return (features, item_ids)

def train_rqvae(features: torch.Tensor, ckpt_dir: Path, fast: bool=False):
    from genrec.models.rqvae import RqVae, QuantizeForwardMode
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import get_linear_schedule_with_warmup
    from tqdm import tqdm
    input_dim = features.shape[1]
    n_layers = 4
    codebook_size = 256
    embed_dim = 32
    hidden_dims = [256, 128, 64, 32]
    epochs = 20 if fast else 500
    batch_size = 2048
    lr = 0.001
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = TensorDataset(features.float())
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    total_steps = epochs * len(dataloader)
    model = RqVae(input_dim=input_dim, embed_dim=embed_dim, hidden_dims=hidden_dims, codebook_size=codebook_size, codebook_kmeans_init=True, codebook_normalize=False, codebook_sim_vq=False, codebook_mode=QuantizeForwardMode.STE, codebook_last_layer_mode=QuantizeForwardMode.SINKHORN, n_layers=n_layers, n_cat_features=0, commitment_weight=0.25).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)
    logger.info(f'Training RQ-VAE on {device} | items={len(features):,}, dim={input_dim}, epochs={epochs}')
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch, in tqdm(dataloader, desc=f'Epoch {epoch + 1}/{epochs}', leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch, gumbel_t=0.2)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(out.loss.item())
        if (epoch + 1) % 50 == 0 or epoch == 0:
            logger.info(f'  Epoch {epoch + 1:3d} loss={np.mean(losses):.4f}')
    ckpt_path = ckpt_dir / 'rqvae_content_final.pt'
    torch.save({'model': model.state_dict(), 'model_config': model.config, 'input_dim': input_dim, 'n_layers': n_layers, 'codebook_size': codebook_size}, ckpt_path)
    logger.info(f'RQ-VAE saved → {ckpt_path}')
    return model

def build_sid_index(model, features: torch.Tensor, item_ids: list, output_dir: Path):
    from torch.utils.data import DataLoader, TensorDataset
    from tqdm import tqdm
    device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(TensorDataset(features.float()), batch_size=2048, shuffle=False)
    all_sids = []
    with torch.no_grad():
        for batch, in tqdm(loader, desc='Inferring SIDs'):
            out = model.get_semantic_ids(batch.to(device), gumbel_t=0.001)
            sids = out.sem_ids.cpu().numpy().tolist()
            all_sids.extend(sids)
    assert len(all_sids) == len(item_ids), f'SID mismatch: {len(all_sids)} vs {len(item_ids)}'
    sid_index = {iid: sid for iid, sid in zip(item_ids, all_sids)}
    out_path = output_dir / 'index_content.json'
    with open(out_path, 'w') as f:
        json.dump(sid_index, f)
    logger.info(f'Saved index_content.json → {out_path}  ({len(sid_index):,} items)')
    unique_sids = len(set((tuple(s) for s in all_sids)))
    logger.info(f'Unique SIDs: {unique_sids:,} / {len(all_sids):,} ({100 * unique_sids / len(all_sids):.1f}%)')
    return str(out_path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed/yambda')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    output_dir = ROOT / args.processed_dir
    sessions_path = output_dir / 'user_sessions.pkl'
    if not sessions_path.exists():
        logger.error(f'user_sessions.pkl not found: {sessions_path}')
        logger.error('Run data/preprocess_yambda.py first')
        sys.exit(1)
    sid_path = output_dir / 'index_content.json'
    if sid_path.exists() and (not args.force):
        logger.info(f'index_content.json exists, skipping (use --force to recompute)')
        return
    feat_cache = output_dir / 'yambda_clmr_features.pt'
    ids_cache = output_dir / 'yambda_clmr_item_ids.json'
    features, item_ids = load_clmr_embeddings(sessions_path, EMBEDDINGS_PATH, feat_cache, ids_cache, args.force)
    logger.info(f'Features: {features.shape}, Items: {len(item_ids):,}')
    ckpt_dir = output_dir / 'rqvae_content'
    ckpt_path = ckpt_dir / 'rqvae_content_final.pt'
    if ckpt_path.exists() and (not args.force):
        logger.info(f'RQ-VAE checkpoint exists: {ckpt_path}')
        from genrec.models.rqvae import RqVae, QuantizeForwardMode
        model = RqVae(input_dim=features.shape[1], embed_dim=32, hidden_dims=[256, 128, 64, 32], codebook_size=256, n_layers=4, n_cat_features=0)
        state = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(state['model'])
        model = model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    else:
        model = train_rqvae(features, ckpt_dir, fast=args.fast)
    build_sid_index(model, features, item_ids, output_dir)
    logger.info('Done.')
if __name__ == '__main__':
    main()
