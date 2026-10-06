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
FEATURES_PATH = ROOT / 'processed' / 'music4all_features.pt'
TRACK_IDS_PATH = ROOT / 'processed' / 'music4all_track_ids.json'
N_LAYERS = 4
CODEBOOK_SIZE = 256
EMBED_DIM = 32
HIDDEN_DIMS = [256, 128, 64, 32]

def train_rqvae(features: torch.Tensor, ckpt_dir: Path, fast: bool=False):
    from genrec.models.rqvae import RqVae, QuantizeForwardMode
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import get_linear_schedule_with_warmup
    from tqdm import tqdm
    input_dim = features.shape[1]
    epochs = 20 if fast else 500
    batch_size = 2048
    lr = 0.001
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = TensorDataset(features.float())
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    total_steps = epochs * len(dataloader)
    model = RqVae(input_dim=input_dim, embed_dim=EMBED_DIM, hidden_dims=HIDDEN_DIMS, codebook_size=CODEBOOK_SIZE, codebook_kmeans_init=True, codebook_normalize=False, codebook_sim_vq=False, codebook_mode=QuantizeForwardMode.STE, codebook_last_layer_mode=QuantizeForwardMode.SINKHORN, n_layers=N_LAYERS, n_cat_features=0, commitment_weight=0.25).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)
    logger.info(f'Training RQ-VAE on {device} | items={len(features):,}, dim={input_dim}, n_layers={N_LAYERS}, codebook_size={CODEBOOK_SIZE}, epochs={epochs}')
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
            logger.info(f'  Epoch {epoch + 1:3d} loss={np.mean(losses):.4f} p_unique_ids={out.p_unique_ids.item():.4f}')
    ckpt_path = ckpt_dir / 'rqvae_diger_pretrain.pt'
    torch.save({'model': model.state_dict(), 'model_config': model.config, 'input_dim': input_dim, 'n_layers': N_LAYERS, 'codebook_size': CODEBOOK_SIZE, 'embed_dim': EMBED_DIM}, ckpt_path)
    logger.info(f'RQ-VAE saved -> {ckpt_path}')
    return model

def sanity_check(model, features: torch.Tensor) -> None:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        z = model.encode(features[:8].float().to(device))
    assert z.shape == (8, EMBED_DIM), f'encode() shape mismatch: {z.shape}'
    logger.info(f'sanity check: encode(features[:8]).shape = {tuple(z.shape)} (OK)')
    with torch.no_grad():
        out = model.get_semantic_ids(features[:8].float().to(device), gumbel_t=0.001)
    assert out.sem_ids.shape == (8, N_LAYERS), f'sem_ids shape mismatch: {out.sem_ids.shape}'
    assert out.residuals.shape == (8, EMBED_DIM, N_LAYERS)
    logger.info(f'sanity check: get_semantic_ids OK, sem_ids[0]={out.sem_ids[0].tolist()}')

def load_and_verify_roundtrip(ckpt_path: Path, input_dim: int, device: torch.device):
    from genrec.models.rqvae import RqVae
    model = RqVae(input_dim=input_dim, embed_dim=EMBED_DIM, hidden_dims=HIDDEN_DIMS, codebook_size=CODEBOOK_SIZE, n_layers=N_LAYERS, n_cat_features=0).to(device)
    model.load_pretrained(str(ckpt_path))
    for layer in model.layers:
        layer.kmeans_initted = True
    logger.info(f'load_pretrained() round trip OK: {ckpt_path} (kmeans_initted fixed)')
    return model

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fast', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--ckpt_dir', default='processed/rqvae_content')
    p.add_argument('--features_path', default=str(FEATURES_PATH))
    p.add_argument('--track_ids_path', default=str(TRACK_IDS_PATH))
    args = p.parse_args()
    ckpt_dir = ROOT / args.ckpt_dir
    ckpt_path = ckpt_dir / 'rqvae_diger_pretrain.pt'
    features_path = Path(args.features_path)
    track_ids_path = Path(args.track_ids_path)
    if not features_path.exists() or not track_ids_path.exists():
        logger.error(f'Required files not found: {features_path} / {track_ids_path}')
        logger.error('Run the content feature step first')
        sys.exit(1)
    features = torch.load(features_path, weights_only=True).float()
    with open(track_ids_path) as f:
        track_ids = json.load(f)
    assert features.shape[0] == len(track_ids), f'features rows ({features.shape[0]}) and track_ids count ({len(track_ids)}) mismatch'
    logger.info(f'Loaded features: {tuple(features.shape)}, track_ids: {len(track_ids):,}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if ckpt_path.exists() and (not args.force):
        logger.info(f'Checkpoint exists: {ckpt_path} loaded; verification only')
        model = load_and_verify_roundtrip(ckpt_path, features.shape[1], device)
    else:
        model = train_rqvae(features, ckpt_dir, fast=args.fast)
        model = load_and_verify_roundtrip(ckpt_path, features.shape[1], device)
    sanity_check(model, features)
    logger.info('Done. DIGER joint training warm-starts from this checkpoint.')
if __name__ == '__main__':
    main()
