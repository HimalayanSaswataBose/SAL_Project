"""Conformer encoder (Gulati et al., 2020) used as the frozen random base W0.

Block layout follows the paper: half-step FFN -> self-attention -> convolution ->
half-step FFN -> LayerNorm, with a 4x convolutional subsampling front end
(10 ms input frames -> 40 ms encoder frames).

Two deliberate deviations, both so that a frozen encoder is a fixed function:
  * Rotary position embeddings instead of Transformer-XL relative positions:
    no extra weights, and attention can use fused SDPA kernels.
  * LayerNorm instead of BatchNorm in the convolution module: BatchNorm running
    statistics would keep changing during "frozen" training and depend on padding.

Pointwise convolutions are written as nn.Linear (mathematically identical) so that
LoRA can target attention, feed-forward and convolution projections uniformly.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Encoder frame j summarises input frames [4j, 4j + 6]; its centre is input frame 4j + 3.
SUBSAMPLING = 4
FRAME_OFFSET = 3


@dataclass(frozen=True)
class ConformerConfig:
    d_model: int = 512
    n_layers: int = 16
    n_heads: int = 8
    ff_mult: int = 4
    conv_kernel: int = 31
    in_dim: int = 80
    subsample_channels: int = 256
    dropout: float = 0.1
    rope_base: float = 10000.0

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


def output_lengths(lengths):
    """Encoder frames produced for `lengths` input frames (two 3x3 stride-2 convs, no padding)."""
    return ((lengths - 1) // 2 - 1) // 2


class Conv2dSubsampling4(nn.Module):
    def __init__(self, in_dim, channels, d_model):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2)
        freq = output_lengths(torch.tensor(in_dim)).item()
        self.out = nn.Linear(channels * freq, d_model)

    def forward(self, x, lengths):
        x = F.relu(self.conv2(F.relu(self.conv1(x.unsqueeze(1)))))  # B, C, T', F'
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        return x, output_lengths(lengths)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, t, device):
        freqs = torch.outer(torch.arange(t, device=device, dtype=torch.float32), self.inv_freq)
        return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, Dh); rotate consecutive channel pairs by position-dependent angles."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return rotated.to(x.dtype)


class FeedForward(nn.Module):
    def __init__(self, d, mult, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w1 = nn.Linear(d, mult * d)
        self.w2 = nn.Linear(mult * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w2(self.drop(F.silu(self.w1(self.norm(x))))))


class SelfAttention(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.n_heads, self.dropout = n_heads, dropout
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x, cos, sin, keep):
        b, t, d = x.shape
        split = lambda y: y.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)
        q = apply_rope(split(self.q(x)), cos, sin)
        k = apply_rope(split(self.k(x)), cos, sin)
        y = F.scaled_dot_product_attention(q, k, split(self.v(x)), attn_mask=keep[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ConvModule(nn.Module):
    def __init__(self, d, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.dw_norm = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, keep):
        y = F.glu(self.pw1(self.norm(x)), dim=-1)
        y = y * keep[..., None]  # stop padding leaking into valid frames through the depthwise conv
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.pw2(F.silu(self.dw_norm(y))))


class ConformerBlock(nn.Module):
    def __init__(self, cfg: ConformerConfig):
        super().__init__()
        d = cfg.d_model
        self.ff1 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = SelfAttention(d, cfg.n_heads, cfg.dropout)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.conv = ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.ff2 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, cos, sin, keep):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn_drop(self.attn(self.attn_norm(x), cos, sin, keep))
        x = x + self.conv(x, keep)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class Conformer(nn.Module):
    def __init__(self, cfg: ConformerConfig):
        super().__init__()
        self.cfg = cfg
        self.subsample = Conv2dSubsampling4(cfg.in_dim, cfg.subsample_channels, cfg.d_model)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_base)
        self.blocks = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.n_layers))

    def forward(self, feats, lengths, return_layers=False):
        """feats: (B, T, in_dim) at 10 ms; lengths: (B,). Returns (B, T', d), lengths'."""
        x, lengths = self.subsample(feats, lengths)
        x = self.in_drop(x)
        keep = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        cos, sin = self.rope(x.shape[1], x.device)
        layers = []
        for block in self.blocks:
            x = block(x, cos, sin, keep)
            if return_layers:
                layers.append(x)
        return (x, lengths, layers) if return_layers else (x, lengths)
