"""LoRA settings for emotion on the random CREMA-D split (as tasks/emotion)."""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.1}
