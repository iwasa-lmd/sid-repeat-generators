import argparse
import gin
import logging
import os
import torch
from datetime import datetime
from genrec.data.schemas import TokenizedSeqBatch
from einops import rearrange
from torch import Tensor

def setup_logger(save_dir: str, name: str='train') -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    log_file = os.path.join(save_dir, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def reset_kv_cache(fn):

    def inner(self, *args, **kwargs):
        self.decoder.reset_kv_cache()
        out = fn(self, *args, **kwargs)
        self.decoder.reset_kv_cache()
        return out
    return inner

def reset_encoder_cache(fn):

    def inner(self, *args, **kwargs):
        if self.jagged_mode:
            self.transformer.cached_enc_output = None
        out = fn(self, *args, **kwargs)
        if self.jagged_mode:
            self.transformer.cached_enc_output = None
        return out
    return inner

def eval_mode(fn):

    def inner(self, *args, **kwargs):
        was_training = self.training
        self.eval()
        out = fn(self, *args, **kwargs)
        self.train(was_training)
        return out
    return inner

def select_columns_per_row(x: Tensor, indices: Tensor) -> torch.Tensor:
    assert x.shape[0] == indices.shape[0]
    assert indices.shape[1] <= x.shape[1]
    B = x.shape[0]
    return x[rearrange(torch.arange(B, device=x.device), 'B -> B 1'), indices]

def maybe_repeat_interleave(x, repeats, dim):
    if not isinstance(x, Tensor):
        return x
    return x.repeat_interleave(repeats, dim=dim)
_RUN_CONTEXT: dict = {}

def get_run_split(default: str='unknown') -> str:
    return _RUN_CONTEXT.get('split', default)

def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('config_path', type=str, help='Path to gin config file.')
    parser.add_argument('--split', type=str, default='beauty', help='Dataset split (beauty, sports, toys, clothing). Replaces {split} in config.')
    parser.add_argument('--gin', action='append', default=[], help='Gin parameter overrides (can be specified multiple times).')
    args = parser.parse_args()
    with open(args.config_path, 'r') as f:
        config_content = f.read()
    if args.split:
        config_content = config_content.replace('{split}', args.split)
    gin.parse_config(config_content)
    if args.gin:
        if args.split:
            args.gin = [g.replace('{split}', args.split) for g in args.gin]
        gin.parse_config(args.gin)
    _RUN_CONTEXT['split'] = args.split
    _RUN_CONTEXT['config_path'] = args.config_path
    return args

@torch.no_grad()
def compute_debug_metrics(batch: TokenizedSeqBatch, model_output=None, prefix: str='') -> dict:
    seq_lengths = batch.seq_mask.sum(axis=1).to(torch.float32)
    prefix = prefix + '_'
    debug_metrics = {prefix + f'seq_length_p{q}': torch.quantile(seq_lengths, q=q).detach().cpu().item() for q in [0.25, 0.5, 0.75, 0.9, 1]}
    if model_output is not None:
        loss_debug_metrics = {prefix + f'loss_{d}': model_output.loss_d[d].detach().cpu().item() for d in range(batch.sem_ids_fut.shape[1])}
        debug_metrics.update(loss_debug_metrics)
    return debug_metrics
