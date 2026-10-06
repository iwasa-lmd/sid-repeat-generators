import gzip
import json
import logging
import os
import urllib.request
import numpy as np
import pandas as pd
import torch
import gin
from torch.utils.data import Dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from typing import Dict, List, Optional
logger = logging.getLogger(__name__)
AMAZON_REVIEW_BASE_URL = 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles'
DATASET_CONFIGS = {'beauty': {'reviews': 'reviews_Beauty_5.json.gz', 'meta': 'meta_Beauty.json.gz'}, 'sports': {'reviews': 'reviews_Sports_and_Outdoors_5.json.gz', 'meta': 'meta_Sports_and_Outdoors.json.gz'}, 'toys': {'reviews': 'reviews_Toys_and_Games_5.json.gz', 'meta': 'meta_Toys_and_Games.json.gz'}, 'clothing': {'reviews': 'reviews_Clothing_Shoes_and_Jewelry_5.json.gz', 'meta': 'meta_Clothing_Shoes_and_Jewelry.json.gz'}, 'home': {'reviews': 'reviews_Home_and_Kitchen_5.json.gz', 'meta': 'meta_Home_and_Kitchen.json.gz'}, 'books': {'reviews': 'reviews_Books_5.json.gz', 'meta': 'meta_Books.json.gz'}, 'arts_crafts_and_sewing': {'reviews': 'reviews_Arts_Crafts_and_Sewing_5.json.gz', 'meta': 'meta_Arts_Crafts_and_Sewing.json.gz'}}

def download_file(url: str, dest_path: str) -> None:
    if os.path.exists(dest_path):
        logger.info(f'File already exists: {dest_path}')
        return
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logger.info(f'Downloading {url} -> {dest_path}')
    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get('content-length', 0))
        with open(dest_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc='Downloading') as pbar:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))
    logger.info(f'Downloaded: {dest_path}')

def parse_gzip_json(path: str):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for line in g:
            try:
                yield json.loads(line.strip())
            except json.JSONDecodeError:
                try:
                    yield eval(line.strip())
                except:
                    continue

@gin.configurable
class AmazonItemDataset(Dataset):

    def __init__(self, root: str='dataset/amazon', split: str='beauty', train_test_split: str='all', encoder_model_name: str='sentence-transformers/sentence-t5-base', force_regenerate: bool=False) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.encoder_model_name = encoder_model_name
        if self.split not in DATASET_CONFIGS:
            raise ValueError(f'Unknown split: {split}. Available: {list(DATASET_CONFIGS.keys())}')
        self.raw_dir = os.path.join(root, 'raw', self.split)
        self.processed_dir = os.path.join(root, 'processed', self.split)
        encoder_short_name = os.path.basename(encoder_model_name.rstrip('/'))
        self.parquet_path = os.path.join(self.processed_dir, f'item_emb_{encoder_short_name}.parquet')
        self._download_if_needed()
        if os.path.exists(self.parquet_path) and (not force_regenerate):
            self._load_embeddings()
        else:
            self._generate_embeddings()
        self._apply_split()

    def _download_if_needed(self) -> None:
        os.makedirs(self.raw_dir, exist_ok=True)
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.raw_dir, config['reviews'])
        if not os.path.exists(reviews_path):
            reviews_url = f"{AMAZON_REVIEW_BASE_URL}/{config['reviews']}"
            download_file(reviews_url, reviews_path)
        meta_path = os.path.join(self.raw_dir, config['meta'])
        if not os.path.exists(meta_path):
            meta_url = f"{AMAZON_REVIEW_BASE_URL}/{config['meta']}"
            download_file(meta_url, meta_path)

    def _load_embeddings(self) -> None:
        df = pd.read_parquet(self.parquet_path)
        self.embeddings = np.stack(df['embedding'].values, axis=0)
        self.dim = self.embeddings.shape[-1]
        logger.info(f'Loaded {len(self.embeddings)} embeddings from {self.parquet_path}')

    def _generate_embeddings(self) -> None:
        os.makedirs(self.processed_dir, exist_ok=True)
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.raw_dir, config['reviews'])
        meta_path = os.path.join(self.raw_dir, config['meta'])
        logger.info('Building item mapping from reviews...')
        item_id_mapping: Dict[str, int] = {}
        for review in tqdm(parse_gzip_json(reviews_path), desc='Processing reviews'):
            asin = review.get('asin')
            if asin and asin not in item_id_mapping:
                item_id_mapping[asin] = len(item_id_mapping) + 1
        logger.info(f'Found {len(item_id_mapping)} unique items')
        logger.info('Loading metadata...')
        item_info: Dict[int, dict] = {}
        for meta in tqdm(parse_gzip_json(meta_path), desc='Processing metadata'):
            asin = meta.get('asin')
            if asin in item_id_mapping:
                item_id = item_id_mapping[asin]
                item_info[item_id] = {'title': meta.get('title'), 'price': meta.get('price'), 'salesRank': meta.get('salesRank'), 'brand': meta.get('brand'), 'categories': meta.get('categories')}
        logger.info(f'Loaded metadata for {len(item_info)} items')
        logger.info(f'Generating embeddings with {self.encoder_model_name}...')
        model = SentenceTransformer(self.encoder_model_name)
        sorted_ids = sorted(item_info.keys())
        texts = []
        for item_id in sorted_ids:
            info = item_info[item_id]
            semantics = f"'title':{info.get('title', '')}\n 'price':{info.get('price', '')}\n 'salesRank':{info.get('salesRank', '')}\n 'brand':{info.get('brand', '')}\n 'categories':{info.get('categories', '')}"
            texts.append(semantics)
        logger.info(f'Batch encoding {len(texts)} items...')
        all_embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
        item_embeddings: List[dict] = []
        for i, item_id in enumerate(sorted_ids):
            item_embeddings.append({'ItemID': item_id, 'embedding': all_embeddings[i].tolist()})
        df = pd.DataFrame(item_embeddings)
        df.to_parquet(self.parquet_path, index=False)
        logger.info(f'Saved embeddings to {self.parquet_path}')
        self.embeddings = np.stack(df['embedding'].values, axis=0)
        self.dim = self.embeddings.shape[-1]

    def _apply_split(self) -> None:
        if self.train_test_split == 'all':
            return
        gen = torch.Generator()
        gen.manual_seed(42)
        is_train = torch.rand(len(self.embeddings), generator=gen) > 0.05
        if self.train_test_split == 'train':
            self.embeddings = self.embeddings[is_train.numpy()]
        elif self.train_test_split == 'eval':
            self.embeddings = self.embeddings[~is_train.numpy()]

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> List[float]:
        return self.embeddings[idx].tolist()

@gin.configurable
class AmazonSeqDataset(Dataset):

    def __init__(self, root: str='dataset/amazon', split: str='beauty', train_test_split: str='train', max_seq_len: int=20, subsample: bool=True, add_disambiguation: bool=True, pretrained_rqvae_path: str='./out/rqvae/amazon/{split}/checkpoint.pt', encoder_model_name: str='sentence-transformers/sentence-t5-base', rqvae_input_dim: int=768, rqvae_embed_dim: int=32, rqvae_hidden_dims: List[int]=[512, 256, 128, 64], rqvae_codebook_size: int=256, rqvae_n_layers: int=3) -> None:
        from genrec.models.rqvae import RqVae
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self._max_seq_len = max_seq_len
        self.add_disambiguation = add_disambiguation
        pretrained_rqvae_path = pretrained_rqvae_path.format(split=self.split)
        item_dataset = AmazonItemDataset(root=root, split=split, train_test_split='all', encoder_model_name=encoder_model_name)
        self.item_embeddings = torch.tensor(item_dataset.embeddings, dtype=torch.float32)
        rqvae = RqVae(input_dim=rqvae_input_dim, embed_dim=rqvae_embed_dim, hidden_dims=rqvae_hidden_dims, codebook_size=rqvae_codebook_size, codebook_kmeans_init=False, codebook_normalize=False, codebook_sim_vq=False, n_layers=rqvae_n_layers, n_cat_features=0, commitment_weight=0.25)
        rqvae.load_pretrained(pretrained_rqvae_path)
        rqvae.eval()
        with torch.no_grad():
            self.sem_ids_list = rqvae.get_semantic_ids(self.item_embeddings).sem_ids.tolist()
        if self.add_disambiguation:
            self.sem_ids_list = self._add_disambiguation_suffix(self.sem_ids_list)
        self._load_sequences()
        self._generate_samples()

    def _add_disambiguation_suffix(self, sem_ids_list: List[List[int]]) -> List[List[int]]:
        from collections import defaultdict
        code_to_items = defaultdict(list)
        for item_id, codes in enumerate(sem_ids_list):
            key = tuple(codes)
            code_to_items[key].append(item_id)
        collision_count = sum((1 for items in code_to_items.values() if len(items) > 1))
        collision_items = sum((len(items) for items in code_to_items.values() if len(items) > 1))
        max_collision = max((len(items) for items in code_to_items.values()))
        logger.info(f'Semantic ID collisions: {collision_count} groups, {collision_items} items affected, max group size: {max_collision}')
        new_sem_ids = []
        for item_id, codes in enumerate(sem_ids_list):
            key = tuple(codes)
            items_with_same_code = code_to_items[key]
            suffix = items_with_same_code.index(item_id)
            new_sem_ids.append(list(codes) + [suffix])
        return new_sem_ids

    def _load_sequences(self) -> None:
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.root, 'raw', self.split, config['reviews'])
        user_sequences: Dict[str, List[tuple]] = {}
        item_id_mapping: Dict[str, int] = {}
        logger.info('Loading user sequences...')
        for review in tqdm(parse_gzip_json(reviews_path), desc='Processing reviews'):
            asin = review.get('asin')
            user_id = review.get('reviewerID')
            timestamp = review.get('unixReviewTime', 0)
            if asin and user_id:
                if asin not in item_id_mapping:
                    item_id_mapping[asin] = len(item_id_mapping)
                item_id = item_id_mapping[asin]
                if user_id not in user_sequences:
                    user_sequences[user_id] = []
                user_sequences[user_id].append((timestamp, item_id))
        self.sequences = []
        self.user_ids = []
        for uid, seq in user_sequences.items():
            seq.sort(key=lambda x: x[0])
            items = [x[1] for x in seq]
            if len(items) >= 5:
                self.sequences.append(items)
                self.user_ids.append(uid)
        logger.info(f'Loaded {len(self.sequences)} user sequences')

    def _generate_samples(self) -> None:
        self.samples = []
        if self.train_test_split == 'train':
            for user_idx, full_seq in enumerate(tqdm(self.sequences, desc='Generating train samples')):
                user_id = hash(self.user_ids[user_idx]) % 10000
                seq = full_seq[:-2]
                for i in range(1, len(seq)):
                    history_items = seq[:i]
                    target_item = seq[i]
                    self.samples.append({'user_id': user_id, 'history': history_items, 'target': target_item})
        elif self.train_test_split == 'valid':
            for user_idx, full_seq in enumerate(self.sequences):
                user_id = hash(self.user_ids[user_idx]) % 10000
                seq = full_seq[:-1]
                self.samples.append({'user_id': user_id, 'history': seq[:-1], 'target': seq[-1]})
        else:
            for user_idx, full_seq in enumerate(self.sequences):
                user_id = hash(self.user_ids[user_idx]) % 10000
                self.samples.append({'user_id': user_id, 'history': full_seq[:-1], 'target': full_seq[-1]})
        logger.info(f'Generated {len(self.samples)} samples for {self.train_test_split}')

    def _truncate_history(self, history: List[int]) -> List[int]:
        if len(history) > self._max_seq_len:
            return history[-self._max_seq_len:]
        return history

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from genrec.data.schemas import SeqData
        sample = self.samples[idx]
        user_id = sample['user_id']
        history_items = self._truncate_history(sample['history'])
        target_item = sample['target']
        item_sem_ids = []
        for item_id in history_items:
            if item_id < len(self.sem_ids_list):
                item_sem_ids.extend(self.sem_ids_list[item_id])
        target_sem_ids = self.sem_ids_list[target_item] if target_item < len(self.sem_ids_list) else [0, 0, 0]
        return SeqData(user_id=user_id, item_ids=item_sem_ids, target_ids=target_sem_ids)
if __name__ == '__main__':
    dataset = AmazonItemDataset(root='dataset/amazon', split='beauty', train_test_split='train', encoder_model_name='sentence-transformers/sentence-t5-base')
    print(f'Dataset size: {len(dataset)}')
    print(f'Embedding dim: {dataset.dim}')
    print(f'First embedding shape: {len(dataset[0])}')
