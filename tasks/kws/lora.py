"""LoRA settings for keyword spotting (Speech Commands v2, 35 words)."""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.05}
