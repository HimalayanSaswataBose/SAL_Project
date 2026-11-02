"""Build the random base encoder W0 deterministically from a seed.

Because W0 is a pure function of (config, seed, torch version), checkpoints only need
the trainable tensors (LoRA + head); `fingerprint` lets a run verify it rebuilt the
same W0 before loading them.
"""
import hashlib
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn

from .configs import CONFIGS, DEFAULT, SMOKE
from .conformer import N_MELS, Conformer, Conv2dSubsampling4

PATCH_STREAM = 3  # SeedSequence key of the patch front end's stream (common/cli.py STREAMS use 1, 2)
PITCH_STREAM = 4  # and of the pitch branch (--use-pitch)


def stream_generator(seed, key):
    return torch.Generator().manual_seed(int(np.random.SeedSequence([seed, key]).generate_state(1)[0]))


def init_weights(model: nn.Module, generator: torch.Generator):
    """Xavier-uniform linears, Kaiming-normal convs (gain for the nonlinearity that follows:
    ReLU unless the conv sets `nonlinearity`), zero biases, unit LayerNorm."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, generator=generator)
            nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity=getattr(module, "nonlinearity", "relu"),
                                    generator=generator)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


def build_encoder(name=DEFAULT, seed=0, in_dim=80, dropout=None, freeze=True, frontend="fbank"):
    """W0 for (config, seed, front end). The seed's generator always initialises the filterbank
    front end first and the blocks next, so for one seed the blocks are identical whichever
    front end is used; a patch front end is then drawn from its own stream of the seed, and so is
    the pitch branch (in_dim > 80), which leaves everything else as it is without pitch."""
    cfg = SMOKE if name == "smoke" else CONFIGS[name]
    cfg = replace(cfg, in_dim=in_dim, frontend=frontend, **({} if dropout is None else {"dropout": dropout}))
    model = Conformer(cfg)
    generator = torch.Generator().manual_seed(seed)
    fbank_front = (model.subsample if frontend == "fbank"
                   else Conv2dSubsampling4(N_MELS, cfg.subsample_channels, cfg.d_model))  # draws only
    init_weights(fbank_front, generator)
    init_weights(model.blocks, generator)
    if frontend != "fbank":
        init_weights(model.subsample, stream_generator(seed, PATCH_STREAM))
    if model.pitch is not None:
        init_weights(model.pitch, stream_generator(seed, PITCH_STREAM))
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
