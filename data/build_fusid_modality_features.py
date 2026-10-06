import argparse
import bz2
import json
import logging
import pickle
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
from data.feature_builder import _zscore_and_pca, build_content_embeddings
from data.music4all_loader import load_all_modalities
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
TAG_VOCAB_SIZE = 4000
TAG_TOPK_PER_TRACK = 20
AUDIO_MODALITIES = ['mfcc', 'ivec', 'blf_spectral', 'essentia']
AUDIO_FINAL_DIM = 256
COOCCUR_MIN_COUNT = 3

def _load_tag_dicts(data_dir: Path) -> Dict[str, Dict[str, float]]:
    tags_path = data_dir / 'id_tags_dict.tsv.bz2'
    out: Dict[str, Dict[str, float]] = {}
    with bz2.open(tags_path, 'rt', encoding='utf-8') as f:
        f.readline()
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            track_id, tag_str = line.split('\t', 1)
            try:
                tag_dict = ast_literal_eval_safe(tag_str)
            except (ValueError, SyntaxError):
                continue
            if tag_dict:
                out[track_id] = tag_dict
    return out

def ast_literal_eval_safe(s: str):
    import ast
    return ast.literal_eval(s)

def build_tag_tfidf(track_ids: List[str], data_dir: Path) -> np.ndarray:
    logger.info('[tags] loading tag dictionary')
    tag_dicts = _load_tag_dicts(data_dir)
    logger.info(f'[tags] tracks with tags: {len(tag_dicts)} / total tracks: {len(track_ids)}')
    doc_freq: Counter = Counter()
    per_track_top_tags: Dict[str, List[Tuple[str, float]]] = {}
    for tid in track_ids:
        d = tag_dicts.get(tid)
        if not d:
            continue
        top = sorted(d.items(), key=lambda kv: -kv[1])[:TAG_TOPK_PER_TRACK]
        per_track_top_tags[tid] = top
        doc_freq.update((tag for tag, _ in top))
    vocab = [tag for tag, _ in doc_freq.most_common(TAG_VOCAB_SIZE)]
    tag_to_col = {tag: i for i, tag in enumerate(vocab)}
    n_docs = len(per_track_top_tags)
    idf = {tag: np.log(n_docs / (1 + doc_freq[tag])) for tag in vocab}
    logger.info(f'[tags] vocabulary size: {len(vocab)}')
    X = np.zeros((len(track_ids), len(vocab)), dtype=np.float32)
    for row, tid in enumerate(track_ids):
        top = per_track_top_tags.get(tid)
        if not top:
            continue
        total_w = sum((w for _, w in top)) or 1.0
        for tag, w in top:
            col = tag_to_col.get(tag)
            if col is not None:
                X[row, col] = w / total_w * idf[tag]
    return X

def build_audio_features(data_dir: Path, track_ids: List[str]) -> np.ndarray:
    logger.info('[audio] loading mfcc+ivec+blf_spectral+essentia')
    modalities = load_all_modalities(str(data_dir), modalities=AUDIO_MODALITIES)
    audio_dims = {'mfcc': None, 'ivec': None, 'blf_spectral': 100, 'essentia': 50}
    features, audio_track_ids = build_content_embeddings(modalities, modality_dims=audio_dims, final_dim=AUDIO_FINAL_DIM, output_dir='/tmp', prefix='fusid_audio_scratch')
    row_of = {tid: i for i, tid in enumerate(audio_track_ids)}
    X = np.zeros((len(track_ids), AUDIO_FINAL_DIM), dtype=np.float32)
    n_missing = 0
    for row, tid in enumerate(track_ids):
        src = row_of.get(tid)
        if src is None:
            n_missing += 1
            continue
        X[row] = features[src].numpy()
    logger.info(f'[audio] missing tracks (zero-filled): {n_missing}/{len(track_ids)}')
    return X

def build_aligned_modality(data_dir: Path, track_ids: List[str], modality_name: str, target_dim: int) -> np.ndarray:
    modalities = load_all_modalities(str(data_dir), modalities=[modality_name])
    df = modalities[modality_name]
    X_full = _zscore_and_pca(df, target_dim, modality_name)
    row_of = {tid: i for i, tid in enumerate(df.index)}
    X = np.zeros((len(track_ids), X_full.shape[1]), dtype=np.float32)
    n_missing = 0
    for row, tid in enumerate(track_ids):
        src = row_of.get(tid)
        if src is None:
            n_missing += 1
            continue
        X[row] = X_full[src]
    logger.info(f'[{modality_name}] missing tracks (zero-filled): {n_missing}/{len(track_ids)}')
    return X

def build_cooccur_embedding(processed_dir: Path, track_ids: List[str], embed_dim: int, device: str, fast: bool, min_sessions: int=5, n_test_sessions: int=10, n_valid_sessions: int=5) -> np.ndarray:
    from genrec.data.music4all_session import build_item_mapping, build_train_only_sessions
    from analysis.lightgcn import build_lightgcn_embeddings
    with open(processed_dir / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    user_sessions = build_train_only_sessions(user_sessions, n_test_sessions=n_test_sessions, n_valid_sessions=n_valid_sessions)
    item_mapping = build_item_mapping(user_sessions, min_sessions=min_sessions, fast=fast)
    logger.info(f'[cooccur] item_mapping coverage: {len(item_mapping):,} / {len(track_ids):,} tracks')
    lg_emb = build_lightgcn_embeddings(user_sessions, item_mapping, embed_dim=embed_dim, epochs=3 if fast else 30, device=device, min_sessions=min_sessions)
    id_to_track = {v: k for k, v in item_mapping.items()}
    track_to_emb = {id_to_track[iid]: emb for iid, emb in lg_emb.items()}
    X = np.zeros((len(track_ids), embed_dim), dtype=np.float32)
    n_missing = 0
    for row, tid in enumerate(track_ids):
        emb = track_to_emb.get(tid)
        if emb is None:
            n_missing += 1
            continue
        X[row] = emb
    logger.info(f'[cooccur] missing tracks (zero-filled): {n_missing}/{len(track_ids)}')
    return (X, user_sessions)

def build_cooccurrence_pairs(user_sessions: dict, min_sessions: int=50) -> Dict[Tuple[str, str], float]:
    logger.info('[pairs] counting within-session co-occurrence')
    pair_count: Counter = Counter()
    item_freq: Counter = Counter()
    for uid, sessions in user_sessions.items():
        if len(sessions) < min_sessions:
            continue
        for sess in sessions:
            tids = sorted(set(sess['track_ids']))
            item_freq.update(tids)
            for a, b in combinations(tids, 2):
                pair_count[a, b] += 1
    logger.info(f'[pairs] unique pairs (before pruning): {len(pair_count):,}')
    scores: Dict[Tuple[str, str], float] = {}
    for (a, b), c in pair_count.items():
        if c < COOCCUR_MIN_COUNT:
            continue
        denom = np.sqrt(item_freq[a] * item_freq[b])
        scores[a, b] = c / denom if denom > 0 else 0.0
    logger.info(f'[pairs] unique pairs (after pruning, count>={COOCCUR_MIN_COUNT}): {len(scores):,}')
    return scores

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--out_dir', default='processed/fusid')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--cooccur_min_sessions', type=int, default=5)
    p.add_argument('--n_test_sessions', type=int, default=10)
    p.add_argument('--n_valid_sessions', type=int, default=5)
    args = p.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'manifest.json'
    if manifest_path.exists() and (not args.force):
        logger.info(f'{manifest_path} exists, skipping (use --force to recompute)')
        return
    processed_dir = ROOT / args.processed_dir
    data_dir = ROOT / args.data_dir
    with open(processed_dir / 'music4all_track_ids.json') as f:
        track_ids = json.load(f)
    if args.fast:
        track_ids = track_ids[:2000]
    logger.info(f'Tracks: {len(track_ids)}')
    modality_tensors = {}
    modality_tensors['tags'] = build_tag_tfidf(track_ids, data_dir)
    modality_tensors['genres'] = build_aligned_modality(data_dir, track_ids, 'genres_tfidf', target_dim=100)
    modality_tensors['lyrics'] = build_aligned_modality(data_dir, track_ids, 'lyrics_word2vec', target_dim=None)
    modality_tensors['audio'] = build_audio_features(data_dir, track_ids)
    cooccur_emb, user_sessions = build_cooccur_embedding(processed_dir, track_ids, embed_dim=128, device=args.device, fast=args.fast, min_sessions=args.cooccur_min_sessions, n_test_sessions=args.n_test_sessions, n_valid_sessions=args.n_valid_sessions)
    modality_tensors['cooccur'] = cooccur_emb
    for name, X in modality_tensors.items():
        path = out_dir / f'{name}.pt'
        torch.save(torch.from_numpy(X), path)
        logger.info(f'Saved: {path} shape={X.shape}')
    pair_scores = build_cooccurrence_pairs(user_sessions, min_sessions=args.cooccur_min_sessions)
    pairs_path = out_dir / 'cooccurrence_pairs.pkl'
    with open(pairs_path, 'wb') as f:
        pickle.dump(pair_scores, f)
    logger.info(f'Saved: {pairs_path} ({len(pair_scores):,} pairs)')
    with open(out_dir / 'track_ids.json', 'w') as f:
        json.dump(track_ids, f)
    manifest = {name: {'path': f'{name}.pt', 'shape': list(X.shape)} for name, X in modality_tensors.items()}
    manifest['cooccurrence_pairs'] = {'path': 'cooccurrence_pairs.pkl', 'n_pairs': len(pair_scores)}
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    logger.info(f'Done: {manifest_path}')
if __name__ == '__main__':
    main()
