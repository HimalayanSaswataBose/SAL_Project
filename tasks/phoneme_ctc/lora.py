"""LoRA settings for CTC phoneme recognition (as tasks/phoneme; baseline architectures use
encoder.arch.LORA_TARGETS instead of `targets`)."""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.05}
