"""Low-rank adapters (Hu et al., 2022) on a frozen base: W = W0 + (alpha / r) * B @ A.

A is Kaiming-uniform and B is zero, so every adapted model starts exactly at W0.
"""
import math

import torch
import torch.nn as nn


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


def apply_lora(model: nn.Module, targets, rank, alpha, dropout=0.0):
    """Wrap every nn.Linear whose qualified name ends with one of `targets`; returns their names."""
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                wrapped.append(full)
    if not wrapped:
        raise ValueError(f"no Linear layers matched LoRA targets {targets}")
    return wrapped


def lora_modules(model: nn.Module):
    return {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}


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
