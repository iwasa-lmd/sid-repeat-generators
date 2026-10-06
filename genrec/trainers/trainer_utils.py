import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List
import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs

@dataclass
class TrainerConfig:
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    gradient_accumulate_every: int = 1
    num_warmup_steps: int = 500
    dataset_folder: str = 'dataset/amazon'
    save_dir_root: str = 'out/'
    split_batches: bool = True
    amp: bool = False
    mixed_precision_type: str = 'fp16'
    wandb_logging: bool = False
    wandb_project: str = 'training'
    wandb_run_name: Optional[str] = None
    wandb_log_interval: int = 10
    save_every_epoch: int = 10
    eval_valid_every_epoch: int = 5
    eval_test_every_epoch: int = 10
    do_eval: bool = True
    resume_from_checkpoint: Optional[str] = None

def set_seed(seed: int, deterministic: bool=False) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_git_sha() -> str:
    try:
        out = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)), stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return 'unknown'

def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not k.startswith('_')}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)

def save_run_results(save_dir: str, model: str, split: str, seed: int, metrics: Dict[str, float], config: Optional[Dict[str, Any]]=None, extra: Optional[Dict[str, Any]]=None) -> str:
    os.makedirs(save_dir, exist_ok=True)
    payload = {'model': model, 'split': split, 'seed': int(seed), 'git_sha': get_git_sha(), 'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'metrics': _jsonable(metrics), 'config': _jsonable(config or {})}
    if extra:
        payload['extra'] = _jsonable(extra)
    path = os.path.join(save_dir, 'results.json')
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path

def setup_accelerator(split_batches: bool=True, gradient_accumulate_every: int=1, amp: bool=False, mixed_precision_type: str='fp16') -> Accelerator:
    nccl_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=30))
    return Accelerator(split_batches=split_batches, gradient_accumulation_steps=gradient_accumulate_every, mixed_precision=mixed_precision_type if amp else 'no', kwargs_handlers=[nccl_kwargs])

def setup_wandb(project: str, run_name: Optional[str]=None, config: Optional[Dict[str, Any]]=None, step_metrics: Optional[Dict[str, str]]=None) -> None:
    wandb.login()
    wandb.init(project=project, name=run_name, config=config)
    if step_metrics:
        for metric_pattern, step_metric in step_metrics.items():
            wandb.define_metric(metric_pattern, step_metric=step_metric)

def save_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scheduler: Optional[Any]=None, epoch: Optional[int]=None, step: Optional[int]=None, extra: Optional[Dict[str, Any]]=None, logger=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict()}
    if scheduler is not None:
        state['scheduler'] = scheduler.state_dict()
    if epoch is not None:
        state['epoch'] = epoch
    if step is not None:
        state['step'] = step
    if extra is not None:
        state.update(extra)
    torch.save(state, path)
    if logger:
        logger.info(f'Saved checkpoint to {path}')

def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer]=None, scheduler: Optional[Any]=None, device: torch.device=torch.device('cpu'), logger=None) -> Dict[str, Any]:
    if logger:
        logger.info(f'Loading checkpoint from {path}')
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
    return checkpoint

def get_parameter_count(model: torch.nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def log_training_info(logger, model: torch.nn.Module, train_dataloader, valid_dataloader=None, test_dataloader=None, device=None) -> None:
    num_params = get_parameter_count(model)
    logger.info(f'Train dataloader: {len(train_dataloader)} batches')
    if valid_dataloader:
        logger.info(f'Valid dataloader: {len(valid_dataloader)} batches')
    if test_dataloader:
        logger.info(f'Test dataloader: {len(test_dataloader)} batches')
    if device:
        logger.info(f'Device: {device}')
    logger.info(f'Trainable parameters: {num_params:,}')
