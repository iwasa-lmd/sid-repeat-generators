import torch
import torch.nn as nn
from torch import Tensor

class SDUDModule(nn.Module):

    def __init__(self, initial_std: float=2.0, lambda_bias: float=1.7):
        super().__init__()
        self.sigma = nn.Parameter(torch.tensor(float(initial_std)))
        self.lambda_bias = lambda_bias

    def get_noise_scale(self) -> Tensor:
        return self.sigma.abs().clamp(min=1e-05, max=100.0)

    def compute_uncertainty_loss(self, task_loss: Tensor) -> Tensor:
        effective_sigma = self.sigma.abs().clamp(min=1e-06) + self.lambda_bias
        denom = 2 * effective_sigma ** 2
        return task_loss / denom + torch.log(effective_sigma)

def build_sdud_module(ud_mode: str, initial_std: float=2.0, lambda_bias: float=1.7):
    if ud_mode not in ('none', 'sdud', 'frqud', 'both'):
        raise ValueError(f'Unsupported ud_mode: {ud_mode}')
    if ud_mode in ('sdud', 'both'):
        return SDUDModule(initial_std=initial_std, lambda_bias=lambda_bias)
    return None
