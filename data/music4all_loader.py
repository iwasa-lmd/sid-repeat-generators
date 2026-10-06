import bz2
import logging
import os
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
MODALITY_FILES = {'mfcc': 'id_mfcc_stats.tsv.bz2', 'ivec': 'id_ivec256.tsv.bz2', 'blf_spectral': 'id_blf_spectral.tsv.bz2', 'essentia': 'id_essentia.tsv.bz2', 'lyrics_tfidf': 'id_lyrics_tf-idf.tsv.bz2', 'vad': 'id_vad_bow.tsv.bz2', 'genres_tfidf': 'id_genres_tf-idf.tsv.bz2', 'lyrics_word2vec': 'id_lyrics_word2vec.tsv.bz2'}
MFCC_MEAN_COLS = [f'MFCC{i:03d}' for i in range(13)]

def _load_tsv_bz2(path: str, id_col: str='id') -> pd.DataFrame:
    logger.info(f'Loading {path}')
    with bz2.open(path, 'rt') as f:
        df = pd.read_csv(f, sep='\t', index_col=id_col, low_memory=False)
    df = df.apply(pd.to_numeric, errors='coerce')
    return df

def _load_mfcc(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['mfcc'])
    df = _load_tsv_bz2(path)
    cols = [c for c in MFCC_MEAN_COLS if c in df.columns]
    return df[cols]

def _load_ivec(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['ivec'])
    return _load_tsv_bz2(path)

def _load_blf_spectral(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['blf_spectral'])
    return _load_tsv_bz2(path)

def _load_essentia(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['essentia'])
    return _load_tsv_bz2(path)

def _load_lyrics_tfidf(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['lyrics_tfidf'])
    return _load_tsv_bz2(path)

def _load_vad(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['vad'])
    return _load_tsv_bz2(path)

def _load_genres_tfidf(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['genres_tfidf'])
    return _load_tsv_bz2(path)

def _load_lyrics_word2vec(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, MODALITY_FILES['lyrics_word2vec'])
    return _load_tsv_bz2(path)
DEFAULT_MODALITIES = ['mfcc', 'ivec', 'blf_spectral', 'essentia', 'lyrics_tfidf', 'vad', 'genres_tfidf']

def load_all_modalities(data_dir: str, modalities: Optional[list]=None, min_tracks_coverage: float=1.0) -> Dict[str, pd.DataFrame]:
    loaders = {'mfcc': _load_mfcc, 'ivec': _load_ivec, 'blf_spectral': _load_blf_spectral, 'essentia': _load_essentia, 'lyrics_tfidf': _load_lyrics_tfidf, 'vad': _load_vad, 'genres_tfidf': _load_genres_tfidf, 'lyrics_word2vec': _load_lyrics_word2vec}
    modalities = DEFAULT_MODALITIES if modalities is None else modalities
    loaders = {k: v for k, v in loaders.items() if k in modalities}
    dfs: Dict[str, pd.DataFrame] = {}
    for name, loader in loaders.items():
        try:
            df = loader(data_dir)
            df = df.dropna(how='all').dropna(axis=1, how='all')
            dfs[name] = df
            logger.info(f'  {name}: {df.shape[0]} tracks × {df.shape[1]} features')
        except FileNotFoundError:
            logger.warning(f'Skipping missing modality: {name}')
    if not dfs:
        raise RuntimeError('No modality files could be loaded.')
    if min_tracks_coverage >= 1.0:
        common_ids = set.intersection(*[set(df.index) for df in dfs.values()])
    else:
        from collections import Counter
        id_counts = Counter()
        for df in dfs.values():
            id_counts.update(df.index)
        threshold = int(min_tracks_coverage * len(dfs))
        common_ids = {tid for tid, cnt in id_counts.items() if cnt >= threshold}
    common_ids = sorted(common_ids)
    logger.info(f'Tracks with full coverage: {len(common_ids)}')
    aligned = {name: df.loc[common_ids] for name, df in dfs.items()}
    return aligned

def get_track_ids(modalities: Dict[str, pd.DataFrame]) -> list:
    return list(next(iter(modalities.values())).index)
