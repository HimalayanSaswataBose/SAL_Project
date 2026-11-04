"""LoRA settings for CPC's phone classification (as tasks/phoneme_ctc: attention q/k/v/o, rsLoRA)."""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.05}
