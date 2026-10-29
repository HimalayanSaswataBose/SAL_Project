"""LoRA settings for phoneme identification.

alpha = alpha_per_sqrt_rank * sqrt(rank) gives the rank-stabilised update scale alpha / r = 4 / sqrt(r)
(rsLoRA, Kalajdzievski 2023): 1.41 at r8, 1 at r16, 0.25 at r256. With Adam, a fixed scale makes each
step's change to B @ A grow with r; at alpha = r (scale 1) the pilot's r256 SSL runs diverged by step 2k.
"""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.05}
