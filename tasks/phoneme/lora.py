"""LoRA settings for phoneme identification.

alpha = alpha_per_rank * rank keeps the update scale alpha / r fixed across the rank sweep.
"""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_rank": 1.0, "dropout": 0.05}
