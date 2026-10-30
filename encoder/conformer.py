"""Conformer encoder (Gulati et al., 2020) used as the frozen random base W0.

Block layout follows the paper: half-step FFN -> self-attention -> convolution ->
half-step FFN -> LayerNorm, with a 4x convolutional subsampling front end
(10 ms input frames -> 40 ms encoder frames). Alternative front end (cfg.frontend="patch"):
AST-style linear embedding of spectrogram patches, emitting the same 40 ms frames. Both front
ends take the 80 log-mel bins only; input channels beyond them (cfg.in_dim > 80: log-F0 and
voicing with --use-pitch) go through PitchEmbedding4, whose output is added to the front end's.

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
N_MELS = 80  # input channels the front ends read; the rest go to PitchEmbedding4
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
    frontend: str = "fbank"        # "fbank": Conv2dSubsampling4; "patch": PatchEmbedding4 (AST-style)
    patch_freq: int = 16           # patch height in mel bins (AST: 16)
    patch_freq_stride: int = 8     # AST uses 10 on 128 bins; 8 tiles 80 bins exactly (9 patches)
    patch_dim: int = 512           # width of the shared patch projection

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


FRONTENDS = ("fbank", "patch")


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


class PatchEmbedding4(nn.Module):
    """AST-style front end (Gong et al., 2021): the log-mel spectrogram is cut into overlapping
    time x frequency patches, each embedded by one shared linear projection (no nonlinearity).

    Patches are 7 frames x 16 bins with strides 4 (time) and 8 (frequency): 9 patches tile the
    80 log-mel bins, and in time patch j covers input frames 4j..4j+6, Conv2dSubsampling4's
    receptive field. Both front ends therefore emit the same 40 ms frames (same output_lengths,
    SUBSAMPLING, FRAME_OFFSET), so the segment readout and the SSL targets are unchanged. Unlike
    AST, the frequency patches of one time step are merged into one token (concatenated, then
    projected to d_model) rather than each being a token: that would make sequences 9x longer,
    and the Conformer's convolution, rotary positions and the segment readout all run along time.
    """
    TIME = 7

    def __init__(self, in_dim, d_model, patch_freq=16, freq_stride=8, patch_dim=512):
        super().__init__()
        self.n_freq = -(-max(0, in_dim - patch_freq) // freq_stride) + 1  # ceil: every bin is covered
        self.pad = (self.n_freq - 1) * freq_stride + patch_freq - in_dim
        self.proj = nn.Conv2d(1, patch_dim, kernel_size=(self.TIME, patch_freq), stride=(SUBSAMPLING, freq_stride))
        self.proj.nonlinearity = "linear"  # read by encoder.build.init_weights: no ReLU follows
        self.out = nn.Linear(patch_dim * self.n_freq, d_model)

    def forward(self, x, lengths):
        x = self.proj(F.pad(x, (0, self.pad)).unsqueeze(1))  # B, E, T', n_freq;  T' = (T - 7) // 4 + 1
        b, e, t, f = x.shape
        x = self.out(x.permute(0, 2, 3, 1).reshape(b, t, f * e))
        return x, output_lengths(lengths)  # equals T' for T >= 7: (T - 7) // 4 + 1 == ((T - 1) // 2 - 1) // 2


class PitchEmbedding4(nn.Module):
    """Frame-level pitch channels (log-F0, voicing) -> d_model, added to the front end's output.

    A linear map of each window of 7 input frames with stride 4, the receptive field and frame
    rate of both front ends (for T >= 7, (T - 7) // 4 + 1 == output_lengths(T)). It is a separate
    branch because Conv2dSubsampling4's unpadded convs never reach input bins 79 and above, so
    channels appended to the 80 mel bins would be dropped; keeping the front ends at 80 bins also
    leaves W0 of the front end and blocks identical with and without pitch (encoder/build.py).
    """
    TIME = 7

    def __init__(self, n_channels, d_model):
        super().__init__()
        self.proj = nn.Conv1d(n_channels, d_model, kernel_size=self.TIME, stride=SUBSAMPLING)
        self.proj.nonlinearity = "linear"  # read by encoder.build.init_weights: unit gain

    def forward(self, x):
        return self.proj(x.transpose(1, 2)).transpose(1, 2)  # B, T', d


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
        assert cfg.frontend in FRONTENDS, cfg.frontend
        self.subsample = (Conv2dSubsampling4(N_MELS, cfg.subsample_channels, cfg.d_model) if cfg.frontend == "fbank"
                          else PatchEmbedding4(N_MELS, cfg.d_model, cfg.patch_freq, cfg.patch_freq_stride, cfg.patch_dim))
        self.pitch = PitchEmbedding4(cfg.in_dim - N_MELS, cfg.d_model) if cfg.in_dim > N_MELS else None
        self.in_drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_base)
        self.blocks = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.n_layers))

    def forward(self, feats, lengths, return_layers=False):
        """feats: (B, T, in_dim) at 10 ms; lengths: (B,). Returns (B, T', d), lengths'."""
        x, lengths = self.subsample(feats[..., :N_MELS], lengths)
        if self.pitch is not None:
            x = x + self.pitch(feats[..., N_MELS:])
        x = self.in_drop(x)
        keep = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        cos, sin = self.rope(x.shape[1], x.device)
        layers = []
        for block in self.blocks:
            x = block(x, cos, sin, keep)
            if return_layers:
                layers.append(x)
        return (x, lengths, layers) if return_layers else (x, lengths)
