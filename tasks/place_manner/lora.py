"""LoRA settings for place / manner of articulation (same targets and sweep as phoneme ID,
so the two tasks differ only in label granularity)."""
from encoder.configs import TARGETS

LORA = {"targets": TARGETS["attn"], "ranks": [8, 16, 32, 64, 128, 256], "alpha_per_sqrt_rank": 4.0, "dropout": 0.05}
