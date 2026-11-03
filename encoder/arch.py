"""Encoders of the data-matched baselines (the user, 2026-11-03), on the same capacity axis as the
Conformer: a random W0 frozen (head only), LoRA on top of it, or every weight trained (full rank).

    hubert  HuBERT Base (Hsu et al., 2021), torchaudio.models.hubert_base: 7 conv layers on the
            waveform (20 ms frames), 12 Transformer layers of 768 (12 heads, FFN 3072); 94.4M.
            Phoneme baseline: HuBERT Base pre-trained on LibriSpeech-100 h only scores PER 13.89 on
            SUPERB PR. We use the architecture only (no self-supervised pre-training).
    cpc     CPC (van den Oord et al., 2018) as in CPC_audio: 5 Conv1d of 512 (kernels 10/8/4/4/4,
            strides 5/4/2/2/2; channel LayerNorm; ReLU) on the waveform -> 10 ms frames, then a GRU of
            256; ~5.8M. Speaker-ID baseline: trained end to end, 98.5% on the CPC split.
    vit     ViT on log-mel patches in the style of AST (Gong et al., 2021): 16 x 16 patches with stride
            10 (overlap 6), a CLS token, 12 pre-LN Transformer layers of 768 (12 heads, MLP 3072); ~86M.
            Emotion baseline: ViT trained from scratch on CREMA-D, 67.81% (SepTr, Ristea et al., 2022).

Every encoder takes (inputs, lengths) and returns (frames (B, T', d), lengths') or, with
return_layers, also the list of layer outputs, like encoder.conformer.Conformer. W0 is a pure
function of the seed: each architecture is built under its own SeedSequence stream and initialised
in its original scheme (BERT-style N(0, 0.02) for the Transformer linears, PyTorch defaults for CPC,
truncated N(0, 0.02) for ViT). LoRA targets per architecture are in LORA_TARGETS.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_STREAM = {"hubert": 5, "cpc": 6, "vit": 7}  # SeedSequence keys (encoder/build.py uses 3 and 4)
# HuBERT variants for the diagnosis of its CTC results (the user, 2026-11-03), on HuBERT's own W0 stream:
#   hubert_cnn  the same encoder, with LoRA on its 7 waveform convolutions as well as on attention
#   hubert_mel  HuBERT's Transformer fed log-mel instead of the waveform: pairs of 10 ms log-mel frames
#               (160 values) through one frozen random linear map to the 512-d frames its convolutions
#               would give, at HuBERT's 20 ms rate; LoRA on attention, as for the Conformer
ALIAS = {"hubert_cnn": "hubert", "hubert_mel": "hubert"}
ARCHS = ("conformer", *ARCH_STREAM, *ALIAS)
INPUT = {"hubert": "wave", "cpc": "wave", "vit": "fbank", "hubert_cnn": "wave", "hubert_mel": "fbank"}
LORA_TARGETS = {
    "hubert": ["attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj"],
    "vit": ["attn.q", "attn.k", "attn.v", "attn.o"],
    # no attention in CPC: every weight matrix of the encoder (convolutions and the GRU's projections)
    "cpc": ["convs.0.conv", "convs.1.conv", "convs.2.conv", "convs.3.conv", "convs.4.conv", "gru.ih", "gru.hh"],
}
LORA_TARGETS["hubert_cnn"] = LORA_TARGETS["hubert"] + [f"feature_extractor.conv_layers.{i}.conv" for i in range(7)]
LORA_TARGETS["hubert_mel"] = LORA_TARGETS["hubert"]


@dataclass(frozen=True)
class ArchConfig:
    name: str
    d_model: int
    n_layers: int
    input: str      # "wave" (16 kHz samples) or "fbank" (80 log-mel bins per 10 ms)
    frame_ms: int


def seed_of(seed, arch):
    return int(np.random.SeedSequence([seed, ARCH_STREAM[ALIAS.get(arch, arch)]]).generate_state(1)[0])


# ------------------------------------------------------------------------------------------ HuBERT

class HubertEncoder(nn.Module):
    def __init__(self, dropout=0.1, small=False):
        super().__init__()
        from torchaudio.models import hubert_base, wav2vec2_model
        # layer drop off: a frozen encoder must be a fixed function (as for the Conformer)
        if small:  # --smoke: 2 layers of 64, same structure
            self.model = wav2vec2_model("group_norm", None, False, 64, dropout, 16, 4, 2, 4, dropout, 128, 0.0,
                                        dropout, False, 0.0, None)
            self.cfg = ArchConfig("hubert_smoke", 64, 2, "wave", 20)
            return
        self.model = hubert_base(encoder_projection_dropout=dropout, encoder_attention_dropout=dropout,
                                 encoder_ff_interm_dropout=0.0, encoder_dropout=dropout, encoder_layer_drop=0.0)
        self.cfg = ArchConfig("hubert_base", 768, 12, "wave", 20)

    def init_weights(self, g):
        for name, m in self.model.named_modules():
            if isinstance(m, nn.Linear):  # fairseq init_bert_params
                nn.init.normal_(m.weight, 0.0, 0.02, generator=g)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d) and "pos_conv" not in name:  # fairseq: kaiming normal
                nn.init.kaiming_normal_(m.weight, generator=g)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, wave, lengths, return_layers=False):
        layers, out_len = self.model.extract_features(wave, lengths)
        return (layers[-1], out_len, layers) if return_layers else (layers[-1], out_len)


class HubertMelEncoder(HubertEncoder):
    """HuBERT's Transformer (and feature projection) fed log-mel: each pair of 10 ms frames (2 x 80) goes
    through a frozen random linear map to 512 values, the width of HuBERT's convolutional features, at
    its 20 ms frame rate. The waveform convolutions are dropped."""

    def __init__(self, dropout=0.1, small=False):
        super().__init__(dropout, small)
        del self.model.feature_extractor
        self.mel_proj = nn.Linear(160, 512)
        self.cfg = ArchConfig(self.cfg.name + "_mel", self.cfg.d_model, self.cfg.n_layers, "fbank", 20)

    def init_weights(self, g):
        super().init_weights(g)
        nn.init.kaiming_normal_(self.mel_proj.weight, generator=g)
        nn.init.zeros_(self.mel_proj.bias)

    def forward(self, feats, lengths, return_layers=False):
        x = feats[..., :80]
        t = x.shape[1] // 2
        x = self.mel_proj(x[:, : 2 * t].reshape(len(x), t, 160))
        n = torch.div(lengths, 2, rounding_mode="floor").clamp(min=1, max=t)
        layers = self.model.encoder.extract_features(x, n)
        return (layers[-1], n, layers) if return_layers else (layers[-1], n)


# ------------------------------------------------------------------------------------------ CPC

class ChannelNorm(nn.Module):
    """CPC_audio's default normalisation: LayerNorm over channels at every time step."""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.LayerNorm(ch)

    def forward(self, x):  # (B, C, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k, s, p):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=s, padding=p)
        self.norm = ChannelNorm(cout)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)))


class GRU(nn.Module):
    """One-layer GRU written with nn.Linear projections (PyTorch's gate equations), so LoRA can wrap
    them like any other Linear: ih (512 -> 768) and hh (256 -> 768)."""

    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.ih, self.hh, self.h = nn.Linear(d_in, 3 * d_hidden), nn.Linear(d_hidden, 3 * d_hidden), d_hidden
        k = d_hidden ** -0.5  # nn.GRU's init: U(-1/sqrt(H), 1/sqrt(H)) for every weight and bias
        self._bound = k

    def init_weights(self, g):
        for p in self.parameters():
            nn.init.uniform_(p, -self._bound, self._bound, generator=g)

    def forward(self, x):  # (B, T, d_in)
        gi = self.ih(x)
        h, out = x.new_zeros(x.shape[0], self.h), []
        for t in range(x.shape[1]):
            r_i, z_i, n_i = gi[:, t].chunk(3, dim=-1)
            r_h, z_h, n_h = self.hh(h).chunk(3, dim=-1)
            r, z = torch.sigmoid(r_i + r_h), torch.sigmoid(z_i + z_h)
            h = (1 - z) * torch.tanh(n_i + r * n_h) + z * h
            out.append(h)
        return torch.stack(out, dim=1)


class CPCEncoder(nn.Module):
    KERNELS, STRIDES, PADDING = (10, 8, 4, 4, 4), (5, 4, 2, 2, 2), (3, 2, 1, 1, 1)

    def __init__(self, hidden=512, d_ar=256, small=False):
        super().__init__()
        hidden, d_ar = (64, 32) if small else (hidden, d_ar)
        chans = [1] + [hidden] * 5
        self.convs = nn.ModuleList(ConvBlock(chans[i], chans[i + 1], k, s, p)
                                   for i, (k, s, p) in enumerate(zip(self.KERNELS, self.STRIDES, self.PADDING)))
        self.gru = GRU(hidden, d_ar)
        self.cfg = ArchConfig("cpc_smoke" if small else "cpc", d_ar, 1, "wave", 10)

    def init_weights(self, g):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):  # PyTorch's default conv init, drawn from the stream
                nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5, generator=g)
                bound = 1 / (m.in_channels * m.kernel_size[0]) ** 0.5
                nn.init.uniform_(m.bias, -bound, bound, generator=g)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        self.gru.init_weights(g)

    def out_lengths(self, n):
        for k, s, p in zip(self.KERNELS, self.STRIDES, self.PADDING):
            n = torch.div(n + 2 * p - k, s, rounding_mode="floor") + 1
        return n

    def forward(self, wave, lengths, return_layers=False):
        x = wave.unsqueeze(1)
        for block in self.convs:
            x = block(x)
        z = x.transpose(1, 2)  # (B, T, 512): CPC's z_t
        c = self.gru(z)        # (B, T, 256): CPC's c_t
        n = self.out_lengths(lengths).clamp(max=c.shape[1])
        return (c, n, [z, c]) if return_layers else (c, n)


# ------------------------------------------------------------------------------------------ ViT

class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        b, t, d = x.shape
        split = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(x)), split(self.v(x)),
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ViTBlock(nn.Module):
    def __init__(self, d, heads, mlp, dropout):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), Attention(d, heads, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViTEncoder(nn.Module):
    """Input: normalised log-mel (B, T, 80), padded with zeros (the mean) or centre-cropped to
    `frames` (fixed, like AST/SepTr's fixed-length clips). Output: the CLS token followed by the
    patch tokens (B, 1 + 7 * T', 768); every token is valid."""

    def __init__(self, frames, n_mels=80, d=768, layers=12, heads=12, mlp=3072, patch=16, stride=10, dropout=0.1,
                 small=False):
        super().__init__()
        if small:  # --smoke
            d, layers, heads, mlp = 64, 2, 4, 128
        self.frames = frames
        self.proj = nn.Conv2d(1, d, kernel_size=patch, stride=stride)
        n = ((n_mels - patch) // stride + 1) * ((frames - patch) // stride + 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 1 + n, d))
        self.blocks = nn.ModuleList(ViTBlock(d, heads, mlp, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.cfg = ArchConfig("vit_smoke" if small else "vit_base", d, layers, "fbank", 10)

    def init_weights(self, g):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02, generator=g)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.cls, std=0.02, generator=g)
        nn.init.trunc_normal_(self.pos, std=0.02, generator=g)

    def forward(self, feats, lengths, return_layers=False):
        x = feats[..., :80]
        if x.shape[1] >= self.frames:
            s = (x.shape[1] - self.frames) // 2
            x = x[:, s:s + self.frames]
        else:
            x = F.pad(x, (0, 0, 0, self.frames - x.shape[1]))
        x = self.proj(x.transpose(1, 2).unsqueeze(1))          # (B, d, F', T')
        x = x.flatten(2).transpose(1, 2)                         # (B, F' * T', d)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        x = self.drop(x)
        layers = []
        for block in self.blocks:
            x = block(x)
            layers.append(x)
        x = self.norm(x)
        n = torch.full((len(x),), x.shape[1], device=x.device, dtype=torch.long)
        return (x, n, layers) if return_layers else (x, n)


def build_arch(arch, seed=0, frames=None, freeze=True, small=False):
    """W0 of a baseline architecture, a pure function of (arch, seed, torch version). small: the tiny
    variant used by --smoke pipeline checks."""
    g = torch.Generator().manual_seed(seed_of(seed, arch))
    with torch.random.fork_rng(devices=[]):  # torchaudio's constructors draw from the global RNG
        torch.manual_seed(seed_of(seed, arch))
        model = ({"hubert": HubertEncoder, "hubert_cnn": HubertEncoder, "hubert_mel": HubertMelEncoder,
                  "cpc": CPCEncoder}[arch](small=small) if arch != "vit" else ViTEncoder(frames, small=small))
    model.init_weights(g)
    for p in model.parameters():
        p.requires_grad_(not freeze)
    return model
