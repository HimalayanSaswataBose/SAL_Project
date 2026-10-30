"""Conformer sizes that land at ~100M full-rank encoder parameters.

    python -m encoder.configs            # table of options with exact (instantiated) counts

Every option uses 64-dim attention heads, a 4x FFN, kernel 31 and a 256-channel
subsampling front end, so the options differ only in depth versus width.

Depth matters for a frozen random encoder: each random block averages frames over time
(near-uniform attention, wide depthwise convolution), so deep stacks collapse. Linear-probe
dev macro-F1 on phone segments from the last block, standard init (input fbank: 0.23):
d512_L16 0.03, d768_L7 0.32, d896_L5 0.37, d1024_L4 0.38, d1152_L3 0.40, d1408_L2 0.42.
The default trades the last bit of retention for four blocks to analyse layer by layer.
"""
from dataclasses import replace

from .conformer import N_MELS, ConformerConfig

CONFIGS = {
    "d384_L28": ConformerConfig(d_model=384, n_layers=28, n_heads=6),
    "d448_L21": ConformerConfig(d_model=448, n_layers=21, n_heads=7),
    "d512_L16": ConformerConfig(d_model=512, n_layers=16, n_heads=8),
    "d640_L10": ConformerConfig(d_model=640, n_layers=10, n_heads=10),
    "d768_L7": ConformerConfig(d_model=768, n_layers=7, n_heads=12),
    "d896_L5": ConformerConfig(d_model=896, n_layers=5, n_heads=14),
    "d1024_L4": ConformerConfig(d_model=1024, n_layers=4, n_heads=16),
    "d1152_L3": ConformerConfig(d_model=1152, n_layers=3, n_heads=18),
    "d1408_L2": ConformerConfig(d_model=1408, n_layers=2, n_heads=22),
}
DEFAULT = "d1024_L4"

# Not an experiment size: a 2-layer model for `--smoke` pipeline checks on the login node.
SMOKE = ConformerConfig(d_model=64, n_layers=2, n_heads=2, subsample_channels=32, patch_dim=32)

# LoRA target groups (module-name suffixes inside each ConformerBlock).
TARGETS = {
    "attn": ["attn.q", "attn.k", "attn.v", "attn.o"],
    "attn+ffn": ["attn.q", "attn.k", "attn.v", "attn.o", "ff1.w1", "ff1.w2", "ff2.w1", "ff2.w2"],
    "all": ["attn.q", "attn.k", "attn.v", "attn.o", "ff1.w1", "ff1.w2", "ff2.w1", "ff2.w2",
            "conv.pw1", "conv.pw2"],
}


def analytic_params(cfg: ConformerConfig, in_dim=None):
    """Closed form: 23d^2 + (K+30)d per block, plus the front end (conv subsampling or patches,
    on the 80 mel bins) and the pitch branch for channels beyond them."""
    d, c, in_dim = cfg.d_model, cfg.subsample_channels, in_dim or cfg.in_dim
    block = 23 * d * d + (cfg.conv_kernel + 30) * d
    if cfg.frontend == "patch":
        e, n_freq = cfg.patch_dim, -(-max(0, N_MELS - cfg.patch_freq) // cfg.patch_freq_stride) + 1
        front = (7 * cfg.patch_freq * e + e) + (n_freq * e * d + d)
    else:
        freq = ((N_MELS - 1) // 2 - 1) // 2
        front = (9 * c + c) + (9 * c * c + c) + (c * freq * d + d)
    pitch = (in_dim - N_MELS) * 7 * d + d if in_dim > N_MELS else 0
    return cfg.n_layers * block + front + pitch


def lora_params(cfg: ConformerConfig, rank, targets="attn"):
    """r * (in + out) per adapted Linear, summed over every block."""
    d, m = cfg.d_model, cfg.ff_mult
    shape = {"attn.q": (d, d), "attn.k": (d, d), "attn.v": (d, d), "attn.o": (d, d),
             "ff1.w1": (d, m * d), "ff1.w2": (m * d, d), "ff2.w1": (d, m * d), "ff2.w2": (m * d, d),
             "conv.pw1": (d, 2 * d), "conv.pw2": (d, d)}
    return cfg.n_layers * sum(rank * sum(shape[t]) for t in TARGETS[targets])


def main():
    from .conformer import Conformer

    ranks = [8, 16, 32, 64, 128, 256]
    print(f"{'name':10s} {'d':>4s} {'L':>3s} {'heads':>5s} {'params':>13s}  "
          + "  ".join(f"r={r:<2d} attn / attn+ffn" for r in ranks))
    for name, cfg in CONFIGS.items():
        n = sum(p.numel() for p in Conformer(cfg).parameters())
        assert n == analytic_params(cfg), (name, n, analytic_params(cfg))
        cells = []
        for r in ranks:
            a, af = lora_params(cfg, r, "attn"), lora_params(cfg, r, "attn+ffn")
            cells.append(f"{100 * a / n:4.2f}% / {100 * af / n:5.2f}%    ")
        star = " *" if name == DEFAULT else ""
        print(f"{name:10s} {cfg.d_model:4d} {cfg.n_layers:3d} {cfg.n_heads:5d} {n:13,d}  "
              + "".join(cells) + star)
    print("* default.  Percentages are LoRA trainable params / full-rank encoder params.")
    for name in (DEFAULT,):
        cfg = replace(CONFIGS[name], frontend="patch")
        n = sum(p.numel() for p in Conformer(cfg).parameters())
        assert n == analytic_params(cfg), (name, "patch", n, analytic_params(cfg))
        print(f"{name} with the AST-style patch front end (--frontend patch): {n:,d} params")


if __name__ == "__main__":
    main()
