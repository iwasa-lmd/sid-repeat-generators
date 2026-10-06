import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from typing import List

def l2norm(x: Tensor, dim: int=-1, eps: float=1e-12) -> Tensor:
    return F.normalize(x, p=2, dim=dim, eps=eps)

class L2Norm(nn.Module):

    def __init__(self, dim: int=-1, eps: float=1e-12) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return l2norm(x, dim=self.dim, eps=self.eps)

class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float=1e-06) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).to(x.dtype)
        return output * self.weight

class SwishLayerNorm(nn.Module):

    def __init__(self, hidden_dim: int, eps: float=1e-05) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.ln(x))

class RootMeanSquareLayerNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-06):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states
