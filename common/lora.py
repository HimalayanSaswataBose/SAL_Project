"""Low-rank adapters (Hu et al., 2022) on a frozen base: W = W0 + (alpha / r) * B @ A.

A is Kaiming-uniform and B is zero, so every adapted model starts exactly at W0.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.scale = rank, alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.lora_drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    @torch.no_grad()
    def delta_weight(self):
        """The learned update (alpha / r) * B @ A, e.g. for per-layer SVD analysis."""
        return self.scale * self.lora_B @ self.lora_A


class LoRAConv1d(nn.Module):
    """LoRA on a convolution (for CPC, which has no attention): the weight W0 (out, in, k), seen as an
    out x (in * k) matrix, gets the update (alpha / r) * B @ A, computed as a rank-r convolution A
    (same kernel, stride and padding as W0) followed by a 1 x 1 convolution B. The rank is capped at
    min(out, in * k): the first CPC layer (512 x 10) cannot take more than 10."""

    def __init__(self, base: nn.Conv1d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        cin, k = base.in_channels, base.kernel_size[0]
        self.rank, self.scale = min(rank, base.out_channels, cin * k), alpha / rank
        self.lora_A = nn.Parameter(torch.empty(self.rank, cin, k))
        self.lora_B = nn.Parameter(torch.zeros(base.out_channels, self.rank, 1))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_drop = nn.Dropout(dropout)

    def forward(self, x):
        b = self.base
        low = F.conv1d(self.lora_drop(x), self.lora_A, stride=b.stride, padding=b.padding)
        return b(x) + F.conv1d(low, self.lora_B) * self.scale

    @torch.no_grad()
    def delta_weight(self):
        return self.scale * torch.einsum("or,rik->oik", self.lora_B[..., 0], self.lora_A)


def apply_lora(model: nn.Module, targets, rank, alpha, dropout=0.0):
    """Wrap every nn.Linear (or nn.Conv1d) whose qualified name ends with one of `targets`; returns
    their names."""
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if not any(full.endswith(t) for t in targets):
                continue
            if isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                wrapped.append(full)
            elif isinstance(child, nn.Conv1d):
                setattr(module, child_name, LoRAConv1d(child, rank, alpha, dropout))
                wrapped.append(full)
    if not wrapped:
        raise ValueError(f"no Linear layers matched LoRA targets {targets}")
    return wrapped


def lora_modules(model: nn.Module):
    return {name: m for name, m in model.named_modules() if isinstance(m, (LoRALinear, LoRAConv1d))}


def configure_encoder(encoder: nn.Module, mode, targets=(), rank=None, alpha=None, dropout=0.0):
    """mode 'lora': frozen W0 + adapters; 'full': every encoder weight trains (full-rank
    baseline from the same W0); 'head': frozen encoder, decoder only (random-projection probe)."""
    for p in encoder.parameters():
        p.requires_grad_(mode == "full")
    if mode == "lora":
        apply_lora(encoder, targets, rank, alpha, dropout)
    elif mode not in ("full", "head"):
        raise ValueError(f"unknown mode {mode}")
    return encoder
