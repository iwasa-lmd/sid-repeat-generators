import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--processed_dir", default=str(ROOT / "processed"))
    p.add_argument("--rqvae_iterations", type=int, default=100000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    from data.feature_builder import build_content_embeddings, load_content_embeddings
    from data.lfm2b_listening import load_and_preprocess
    from data.music4all_loader import load_all_modalities
    from analysis.sid_comparison import train_rqvae_on_embeddings

    os.makedirs(args.processed_dir, exist_ok=True)
    feat_path = os.path.join(args.processed_dir, "music4all_features.pt")
    ids_path = os.path.join(args.processed_dir, "music4all_track_ids.json")
    if not args.force and os.path.exists(feat_path) and os.path.exists(ids_path):
        features, track_ids = load_content_embeddings(args.processed_dir)
    else:
        modalities = load_all_modalities(args.data_dir)
        features, track_ids = build_content_embeddings(modalities, final_dim=512, output_dir=args.processed_dir)

    load_and_preprocess(
        data_dir=args.data_dir,
        valid_track_ids=None,
        cache_dir=args.processed_dir,
        force=args.force,
        min_sessions=10,
    )

    content_path = os.path.join(args.processed_dir, "index_content.json")
    if args.force or not os.path.exists(content_path):
        train_rqvae_on_embeddings(
            embeddings=features.numpy(),
            track_ids=track_ids,
            output_path=content_path,
            iterations=args.rqvae_iterations,
            device=args.device,
        )
    logger.info("done: %s", args.processed_dir)


if __name__ == "__main__":
    main()
