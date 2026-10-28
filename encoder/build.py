"""Build the random base encoder W0 deterministically from a seed.

Because W0 is a pure function of (config, seed, torch version), checkpoints only need
the trainable tensors (LoRA + head); `fingerprint` lets a run verify it rebuilt the
same W0 before loading them.
"""
import hashlib
from dataclasses import replace

import torch
import torch.nn as nn

from .configs import CONFIGS, DEFAULT, SMOKE
from .conformer import Conformer


def init_weights(model: nn.Module, generator: torch.Generator):
    """Xavier-uniform linears, Kaiming-normal convs, zero biases, unit LayerNorm."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, generator=generator)
            nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu", generator=generator)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


def build_encoder(name=DEFAULT, seed=0, in_dim=80, dropout=None, freeze=True):
    cfg = SMOKE if name == "smoke" else CONFIGS[name]
    cfg = replace(cfg, in_dim=in_dim, **({} if dropout is None else {"dropout": dropout}))
    model = Conformer(cfg)
    init_weights(model, torch.Generator().manual_seed(seed))
    for p in model.parameters():
        p.requires_grad_(not freeze)
    return model


@torch.no_grad()
def fingerprint(model: nn.Module):
    """sha256 over every base (non-LoRA) parameter, in name order.

    LoRA wrapping renames `x.q.weight` to `x.q.base.weight`; names are normalised so the
    fingerprint is the same before and after adapters are attached.
    """
    h = hashlib.sha256()
    params = {n.replace(".base.", "."): p for n, p in model.named_parameters() if ".lora_" not in n}
    for name in sorted(params):
        h.update(name.encode())
        h.update(params[name].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
