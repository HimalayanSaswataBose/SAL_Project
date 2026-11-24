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
    vit_s2  ViT for phoneme recognition (the user, 2026-11-16: complete the ViT baseline there): the same
            16 x 16 patches, stride 10 across frequency but 2 across time, so CTC gets one token per 20 ms
            as MelHuBERT and TERA-20ms (at AST's 100 ms steps, 44% of train-clean-100 utterances have more
            phones than tokens). The 7 frequency patches of each step are concatenated and linearly mapped
            to 768 (as conformer_vitfe joins them), learned positions per step, the same 12 pre-LN layers
            with padding masked, no CLS token; ~90M.
    tera    TERA-large / Mockingjay (Liu et al., 2020, 2021; the user, 2026-11-04): 80 log-mel per 10 ms
            frame (no downsampling, as TERA), a linear input projection with sinusoidal positions, then 12
            post-LN BERT layers of 768 (12 heads, FFN 3072, GELU); BERT init N(0, 0.02); 85.1M. Phoneme
            baselines: LibriSpeech 41-class phone classification (TERA-base pre-trained on the same 100 h,
            ~70.8% linear; Mockingjay 67.51%) and SUPERB PR (Mockingjay, LibriSpeech 360 h: PER 70.19).
    tera_s2 the same encoder on 20 ms frames (the user, 2026-11-13: compare against the best-trained TERA):
            pairs of 10 ms log-mel frames concatenated (160 -> 768). Of the 2026-11-12 phoneme CTC
            diagnostics (lr 1e-4 + warmup 2000, pre-LN, both, 20 ms) it learned fastest (dev PER .256 at 6k
            steps; the 10 ms original stays at 1.0 to 15k).

Every encoder takes (inputs, lengths) and returns (frames (B, T', d), lengths') or, with
return_layers, also the list of layer outputs, like encoder.conformer.Conformer. W0 is a pure
function of the seed: each architecture is built under its own SeedSequence stream and initialised
in its original scheme (BERT-style N(0, 0.02) for the Transformer linears, PyTorch defaults for CPC,
truncated N(0, 0.02) for ViT). LoRA targets per architecture are in LORA_TARGETS.
"""
import functools
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

ARCH_STREAM = {"hubert": 5, "cpc": 6, "vit": 7, "tera": 9}  # SeedSequence keys (encoder/build.py: 3, 4; PROJ_STREAM: 8)
# HuBERT variants for the diagnosis of its CTC results (the user, 2026-11-03), on HuBERT's own W0 stream:
#   hubert_cnn  the same encoder, with LoRA on its 7 waveform convolutions as well as on attention
#   hubert_mel  HuBERT's Transformer fed log-mel instead of the waveform: pairs of 10 ms log-mel frames
#               (160 values) through one frozen random linear map to the 512-d frames its convolutions
#               would give, at HuBERT's 20 ms rate; LoRA on attention, as for the Conformer
ALIAS = {"hubert_cnn": "hubert", "hubert_mel": "hubert", "tera_s2": "tera", "vit_s2": "vit"}
# Head-to-heads (the user, 2026-11-03 21:40): our Conformer's 4 blocks (d 1024, 16 heads; W0 blocks of
# encoder.build for the seed) on a baseline's own input system, whose random front end is taken from that
# baseline's W0; a new linear map (stream 8) takes the front end's frames to 1024. "_conv" variants put
# LoRA on the front end's convolutions as well as on attention.
#   conformer_hubertfe[_conv]  waveform -> HuBERT's 7 conv layers (20 ms, 512)       vs HuBERT
#   conformer_mel20            log-mel frame pairs -> hubert_mel's linear map (20 ms) vs MelHuBERT-20ms
#   conformer_cpcfe[_conv]     waveform -> CPC's 5 conv layers (10 ms, 512)          vs CPC
#   conformer_vitfe            log-mel 16 x 16 patches, stride 10 -> ViT's patch embedding; the 7
#                              frequency patches of each 100 ms step concatenated     vs ViT
H2H = {"conformer_hubertfe": ("hubert", "wave", 20), "conformer_hubertfe_conv": ("hubert", "wave", 20),
       "conformer_mel20": ("hubert_mel", "fbank", 20), "conformer_cpcfe": ("cpc", "wave", 10),
       "conformer_cpcfe_conv": ("cpc", "wave", 10), "conformer_vitfe": ("vit", "fbank", 100)}
PROJ_STREAM = 8
# No encoder at all (the user, 2026-11-04): SUPERB's FBANK upstream, the input features themselves, so the
# head is the only thing trained (head mode only; SUPERB PR: PER 82.01). See FbankFeatures.
PLAIN = ("fbank",)
ARCHS = ("conformer", *ARCH_STREAM, *ALIAS, *H2H, *PLAIN)
INPUT = {"hubert": "wave", "cpc": "wave", "vit": "fbank", "hubert_cnn": "wave", "hubert_mel": "fbank",
         "fbank": "fbank", "tera": "fbank", "tera_s2": "fbank", "vit_s2": "fbank", **{k: v[1] for k, v in H2H.items()}}
LORA_TARGETS = {
    "hubert": ["attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj"],
    "vit": ["attn.q", "attn.k", "attn.v", "attn.o"],
    # no attention in CPC: every weight matrix of the encoder (convolutions and the GRU's projections)
    "cpc": ["convs.0.conv", "convs.1.conv", "convs.2.conv", "convs.3.conv", "convs.4.conv", "gru.ih", "gru.hh"],
}
LORA_TARGETS["fbank"] = []  # nothing to adapt
LORA_TARGETS["tera"] = LORA_TARGETS["vit"]  # attention q/k/v/o of every layer
LORA_TARGETS["tera_s2"] = LORA_TARGETS["tera"]
LORA_TARGETS["vit_s2"] = LORA_TARGETS["vit"]
LORA_TARGETS["hubert_cnn"] = LORA_TARGETS["hubert"] + [f"feature_extractor.conv_layers.{i}.conv" for i in range(7)]
LORA_TARGETS["hubert_mel"] = LORA_TARGETS["hubert"]
_ATTN = ["attn.q", "attn.k", "attn.v", "attn.o"]  # the Conformer blocks' attention, as encoder.configs TARGETS
LORA_TARGETS.update({"conformer_hubertfe": _ATTN, "conformer_mel20": _ATTN, "conformer_cpcfe": _ATTN,
                     "conformer_vitfe": _ATTN,
                     "conformer_hubertfe_conv": _ATTN + [f"front.conv_layers.{i}.conv" for i in range(7)],
                     "conformer_cpcfe_conv": _ATTN + [f"front.convs.{i}.conv" for i in range(5)]})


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
    label_map = (2, 0)  # frame j: samples 320j .. 320j + 399, centred on 10 ms label frame 2j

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
        x, out_len = self.conv_features(wave, lengths)  # = self.model.extract_features, front end checkpointed
        layers = self.model.encoder.extract_features(x, out_len)
        return (layers[-1], out_len, layers) if return_layers else (layers[-1], out_len)

    def conv_features(self, wave, lengths):
        """The waveform convolutions (torchaudio FeatureExtractor.forward). When they train (full rank), each
        layer is checkpointed: 2026-11-13, emotion_random full rank ran out of memory on a 12 GB GPU (11 GB in
        use) storing conv, GroupNorm and GELU outputs of 5 s CREMA-D clips at 3.2 ms. The layers have no
        dropout, so the recomputed values are the same numbers."""
        fe = self.model.feature_extractor
        if not (self.training and torch.is_grad_enabled() and any(p.requires_grad for p in fe.parameters())):
            return fe(wave, lengths)
        x = wave.unsqueeze(1)
        for layer in fe.conv_layers:
            x, lengths = torch.utils.checkpoint.checkpoint(layer, x, lengths, use_reentrant=False)
        return x.transpose(1, 2), lengths

    def front_and_lengths(self, x, lengths):
        return self.model.feature_extractor(x, lengths)

    def ssl_forward(self, x, lengths, make_mask, mask_emb):
        """HuBERT pre-training's forward: the frames chosen by make_mask(lengths, T) are replaced by the
        learned mask embedding after the feature projection (as fairseq's HuBERT); returns the last
        layer, the frame lengths and the mask."""
        feats, n = self.front_and_lengths(x, lengths)
        h, attn = self.model.encoder._preprocess(feats, n)
        mask = make_mask(n, h.shape[1])
        h = torch.where(mask[..., None], mask_emb.to(h.dtype), h)
        return self.model.encoder.transformer.get_intermediate_outputs(h, attn)[-1], n, mask


class HubertMelEncoder(HubertEncoder):
    label_map = (2, 0.5)  # frame j: log-mel frames 2j and 2j + 1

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

    def front_and_lengths(self, feats, lengths):
        x = feats[..., :80]
        t = x.shape[1] // 2
        return (self.mel_proj(x[:, : 2 * t].reshape(len(x), t, 160)),
                torch.div(lengths, 2, rounding_mode="floor").clamp(min=1, max=t))

    def forward(self, feats, lengths, return_layers=False):
        x, n = self.front_and_lengths(feats, lengths)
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
    # frame j covers samples 160j - 153 .. 160j + 311 (padding included): centre 160j + 79, the centre of
    # 10 ms label frame j - 0.76 (label frame t is centred on sample 160t + 200); common/model.py FrameHead
    label_map = (1, -0.756)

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

    def forward(self, x, key_mask=None):
        b, t, d = x.shape
        split = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(x)), split(self.v(x)),
                                           attn_mask=None if key_mask is None else key_mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ViTBlock(nn.Module):
    def __init__(self, d, heads, mlp, dropout):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), Attention(d, heads, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp, d), nn.Dropout(dropout))

    def forward(self, x, key_mask=None):
        x = x + self.attn(self.norm1(x), key_mask)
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


class ViTFrameEncoder(nn.Module):
    """vit_s2 (module docstring): ViT's patches with a 20 ms time stride, one token per step. Input:
    normalised log-mel (B, T, 80); padded by 7 frames before and 8 after, so step j's 16-frame patch is
    centred between 10 ms frames 2j and 2j + 1 and T frames give ceil(T / 2) steps. Output (B, T', 768)."""
    label_map = (2, 0.5)  # as hubert_mel: 10 ms frames 2j and 2j + 1 -> step j
    MAX_STEPS = 1800  # 36 s; the longest phoneme_ctc utterance (test-clean) is 34.9 s

    def __init__(self, n_mels=80, d=768, layers=12, heads=12, mlp=3072, patch=16, stride=10, step=2, dropout=0.1,
                 small=False):
        super().__init__()
        if small:  # --smoke
            d, layers, heads, mlp = 64, 2, 4, 128
        self.patch, self.step = patch, step
        self.proj = nn.Conv2d(1, d, kernel_size=patch, stride=(stride, step))
        self.merge = nn.Linear(((n_mels - patch) // stride + 1) * d, d)
        self.pos = nn.Parameter(torch.zeros(1, self.MAX_STEPS, d))
        self.blocks = nn.ModuleList(ViTBlock(d, heads, mlp, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.cfg = ArchConfig("vit_smoke_s2" if small else "vit_base_s2", d, layers, "fbank", 10 * step)

    def init_weights(self, g):  # as ViTEncoder
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02, generator=g)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.pos, std=0.02, generator=g)

    def forward(self, feats, lengths, return_layers=False):
        left = (self.patch - self.step) // 2
        x = F.pad(feats[..., :80], (0, 0, left, self.patch - 1 - left))
        x = self.proj(x.transpose(1, 2).unsqueeze(1))           # (B, d, F', T')
        x = self.merge(x.permute(0, 3, 2, 1).flatten(2))         # (B, T', F' * d) -> (B, T', d)
        t = x.shape[1]
        assert t <= self.MAX_STEPS, f"{t} steps > MAX_STEPS {self.MAX_STEPS}"
        x = self.drop(x + self.pos[:, :t])
        n = torch.div(lengths.to(x.device) + self.step - 1, self.step, rounding_mode="floor").clamp(1, t)
        key_mask = torch.arange(t, device=x.device)[None, :] < n[:, None]
        layers = []
        for block in self.blocks:
            x = block(x, key_mask)
            layers.append(x)
        x = self.norm(x)
        return (x, n, layers) if return_layers else (x, n)


class PostLNBlock(nn.Module):
    """A BERT layer: attention and feed-forward sublayers, each with dropout, a residual and LayerNorm after."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.attn, self.norm1 = Attention(d, heads, dropout), nn.LayerNorm(d, eps=1e-12)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.norm2, self.drop = nn.LayerNorm(d, eps=1e-12), nn.Dropout(dropout)

    def forward(self, x, key_mask):
        x = self.norm1(x + self.drop(self.attn(x, key_mask)))
        return self.norm2(x + self.drop(self.ffn(x)))


class TeraEncoder(nn.Module):
    """TERA-large / Mockingjay (see the module docstring): frame-level, so frames and lengths pass through."""
    label_map = (1, 0)

    def __init__(self, d=768, layers=12, heads=12, ffn=3072, dropout=0.1, n_mels=80, small=False, stack=1):
        super().__init__()
        if small:  # --smoke
            d, layers, heads, ffn = 64, 2, 4, 128
        # stack > 1 (tera_s2): `stack` consecutive 10 ms frames concatenated per encoder frame (20 ms at 2)
        self.stack = stack
        self.input, self.norm, self.drop = nn.Linear(n_mels * stack, d), nn.LayerNorm(d, eps=1e-12), nn.Dropout(dropout)
        self.blocks = nn.ModuleList(PostLNBlock(d, heads, ffn, dropout) for _ in range(layers))
        name = ("tera_smoke" if small else "tera_large") + (f"_s{stack}" if stack > 1 else "")
        self.cfg = ArchConfig(name, d, layers, "fbank", 10 * stack)
        if stack > 1:  # 10 ms label t -> encoder frame round((t - offset) / stack), the frame's centre
            self.label_map = (stack, (stack - 1) / 2)

    def init_weights(self, g):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02, generator=g)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def positions(t, d, device):
        pos = torch.arange(t, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-np.log(10000.0) / d))
        pe = torch.zeros(t, d, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def forward(self, feats, lengths, return_layers=False):
        m = feats[..., :80]
        if self.stack > 1:  # as the 2026-11-12 diagnostic tera_stack2 (analysis/results/debug/debug_wrap.py)
            t = m.shape[1] // self.stack
            m = m[:, : self.stack * t].reshape(len(m), t, 80 * self.stack)
            lengths = torch.div(lengths.to(m.device), self.stack, rounding_mode="floor").clamp(1, t)
        x = self.input(m)
        x = self.drop(self.norm(x + self.positions(x.shape[1], x.shape[2], x.device).to(x.dtype)))
        key_mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        layers = []
        for block in self.blocks:
            x = block(x, key_mask)
            layers.append(x)
        return (x, lengths, layers) if return_layers else (x, lengths)


class ConformerOn(nn.Module):
    """Our Conformer's blocks on a baseline's input system (see H2H). forward(x, lengths, return_layers,
    frame_mask): frame_mask (B, T') zeroes encoder frames after the front end, for masked reconstruction;
    recon_target gives each encoder frame's log-mel frames (rate x 80) as reconstruction targets."""

    def __init__(self, arch, front, d_front, blocks, rope, frames=None, dropout=0.1):
        super().__init__()
        base, inp, ms = H2H[arch]
        self.arch, self.front, self.frames, self.rate = arch, front, frames, ms // 10
        # 2026-11-12: our blocks at CPC's 10 ms rate (64 x 1.28 s crops, vm = two encoder passes) did not fit a
        # 12 GB GPU even alone; recomputing each block's activations in the backward pass keeps the batch as is
        self.checkpoint = arch.startswith("conformer_cpcfe")
        self.proj = nn.Sequential(nn.LayerNorm(d_front), nn.Linear(d_front, blocks[0].attn.q.in_features))
        self.in_drop, self.rope, self.blocks = nn.Dropout(dropout), rope, blocks
        self.cfg = ArchConfig(arch, blocks[0].attn.q.in_features, len(blocks), inp, ms)
        self._mel = None

    def front_frames(self, x, lengths):
        """(B, T', d_front) frames of the input system and their lengths."""
        if self.arch.startswith("conformer_hubertfe"):
            return self.front(x, lengths)
        if self.arch.startswith("conformer_cpcfe"):
            h = x.unsqueeze(1)
            for block in self.front.convs:
                h = block(h)
            n = self.front.out_lengths(lengths).clamp(max=h.shape[-1])
            return h.transpose(1, 2), n
        if self.arch == "conformer_mel20":
            m = x[..., :80]
            t = m.shape[1] // 2
            return self.front(m[:, : 2 * t].reshape(len(m), t, 160)), torch.div(lengths, 2, rounding_mode="floor").clamp(1, t)
        m = self.fixed(x)  # conformer_vitfe
        h = self.front(m.transpose(1, 2).unsqueeze(1))       # (B, 768, 7, T')
        h = h.permute(0, 3, 2, 1).flatten(2)                  # (B, T', 7 * 768)
        return h, self.vit_valid(lengths).clamp(max=h.shape[1])

    def fixed(self, x):
        """ViT's fixed-length input: centre-crop or zero-pad the log-mel to `frames`."""
        m = x[..., :80]
        if m.shape[1] >= self.frames:
            s = (m.shape[1] - self.frames) // 2
            return m[:, s:s + self.frames]
        return F.pad(m, (0, 0, 0, self.frames - m.shape[1]))

    def out_lengths(self, lengths):
        if self.arch.startswith("conformer_hubertfe"):
            n = lengths
            for layer in self.front.conv_layers:  # torchaudio's ConvLayerBlock keeps them (LoRA may wrap .conv)
                n = torch.div(n - layer.kernel_size, layer.stride, rounding_mode="floor") + 1
            return n
        if self.arch.startswith("conformer_cpcfe"):
            return self.front.out_lengths(lengths)
        if self.arch == "conformer_mel20":
            return torch.div(lengths, 2, rounding_mode="floor")
        return self.vit_valid(lengths)

    def vit_valid(self, lengths):
        """conformer_vitfe: encoder frames whose 16-frame patches reach real audio (frame j starts at input
        frame 10j); the rest cover only the zero padding of a short clip and are padding (2026-11-12: with
        zero-bias W0 they reach every LayerNorm as exact zero vectors, whose gradients overflowed under LoRA)."""
        t = (self.frames - 16) // 10 + 1
        real = lengths.clamp(max=self.frames)
        return torch.div(real + 9, 10, rounding_mode="floor").clamp(1, t)

    @torch.no_grad()
    def recon_target(self, x, lengths, t_enc):
        """(B, t_enc, rate * 80) log-mel frames behind each encoder frame. Log-mel inputs give their own
        normalised frames; waveform inputs get a log-mel computed here (25 ms window, 10 ms hop, 80 bins,
        standardised over the batch), as their batches carry no filterbank."""
        if self.cfg.input == "wave":
            if self._mel is None:
                import torchaudio
                self._mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, win_length=400, hop_length=160,
                                                                 n_mels=80, center=False).to(x.device)
            with torch.autocast(device_type=x.device.type, enabled=False):
                m = (self._mel(x.float()) + 1e-6).log().transpose(1, 2)    # (B, T10, 80)
            m = (m - m.mean((0, 1))) / (m.std((0, 1)) + 1e-5)
        else:
            m = self.fixed(x) if self.arch == "conformer_vitfe" else x[..., :80].float()
        need = t_enc * self.rate
        m = F.pad(m, (0, 0, 0, max(0, need - m.shape[1])))[:, :need]
        return m.reshape(len(m), t_enc, self.rate * 80)

    def ssl_forward(self, x, lengths, make_mask, mask_emb):
        """HuBERT-style pre-training forward (see HubertEncoder.ssl_forward)."""
        n = self.out_lengths(lengths)
        mask = make_mask(n, int(n.max()))
        h, n = self.forward(x, lengths, frame_mask=mask, mask_emb=mask_emb)
        return h, n, mask[:, : h.shape[1]]

    def forward(self, x, lengths, return_layers=False, frame_mask=None, mask_emb=None):
        h, n = self.front_frames(x, lengths)
        h = self.proj(h)
        if frame_mask is not None:  # masked frames: zeros (masked reconstruction) or a learned embedding
            m = frame_mask[:, : h.shape[1]]
            if m.shape[1] < h.shape[1]:  # the mask covers the longest valid length (vitfe: may be < T')
                m = F.pad(m, (0, h.shape[1] - m.shape[1]), value=False)
            m = m[..., None]
            h = h.masked_fill(m, 0.0) if mask_emb is None else torch.where(m, mask_emb.to(h.dtype), h)
        h = self.in_drop(h)
        keep = torch.arange(h.shape[1], device=h.device)[None, :] < n[:, None]
        cos, sin = self.rope(h.shape[1], h.device)
        layers = []
        for block in self.blocks:
            if self.checkpoint and self.training and torch.is_grad_enabled():  # same numbers (RNG replayed)
                h = torch.utils.checkpoint.checkpoint(block, h, cos, sin, keep, use_reentrant=False)
            else:
                h = block(h, cos, sin, keep)
            layers.append(h)
        return (h, n, layers) if return_layers else (h, n)


def build_h2h(arch, seed=0, frames=None, small=False):
    """ConformerOn: the front end from the baseline's W0, the Conformer blocks from ours, the 1024-d map
    from its own stream."""
    from .build import build_encoder
    base = H2H[arch][0]
    ref = build_arch(base, seed, frames=frames, freeze=False, small=small)
    if base == "hubert":
        front, d_front = ref.model.feature_extractor, 512
    elif base == "hubert_mel":
        front, d_front = ref.mel_proj, 512
    elif base == "cpc":
        front, d_front = ref, ref.convs[0].conv.out_channels
    else:
        front, d_front = ref.proj, ref.proj.out_channels * ((80 - 16) // 10 + 1)
    conformer = build_encoder("smoke" if small else "d1024_L4", seed=seed, freeze=False)
    model = ConformerOn(arch, front, d_front, conformer.blocks, conformer.rope, frames)
    if base == "cpc":
        model.front.gru = None  # only its convolutions are the input system
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, PROJ_STREAM]).generate_state(1)[0]))
    nn.init.ones_(model.proj[0].weight)
    nn.init.zeros_(model.proj[0].bias)
    nn.init.xavier_uniform_(model.proj[1].weight, generator=g)
    nn.init.zeros_(model.proj[1].bias)
    return model


class FbankFeatures(nn.Module):
    """SUPERB's FBANK upstream (s3prl baseline/fbank.yaml): 80 log-mel bins with first and second deltas
    (HTK regression over +-2 frames) and per-utterance mean / variance normalisation -> 240 values per
    10 ms frame. No parameters; the log-mel arrive already normalised with the training set's statistics
    (common/data.py), which the per-utterance CMVN supersedes."""
    label_map = (1, 0)

    def __init__(self, deltas=2):
        super().__init__()
        self.deltas = deltas
        self.cfg = ArchConfig("fbank", 80 * (1 + deltas), 1, "fbank", 10)

    @staticmethod
    def delta(x):  # (B, T, C): HTK/Kaldi regression deltas, window 5, edges repeated
        p = F.pad(x.transpose(1, 2), (2, 2), mode="replicate").transpose(1, 2)
        return (2 * (p[:, 4:] - p[:, :-4]) + (p[:, 3:-1] - p[:, 1:-3])) / 10.0

    def init_weights(self, g):
        pass

    def forward(self, feats, lengths, return_layers=False):
        x = feats[..., :80].float()
        feats_out = [x]
        for _ in range(self.deltas):
            feats_out.append(self.delta(feats_out[-1]))
        x = torch.cat(feats_out, -1)
        valid = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]).unsqueeze(-1)
        n = lengths.to(x.device).clamp(min=1)[:, None, None].float()
        mean = (x * valid).sum(1, keepdim=True) / n
        std = (((x - mean) ** 2 * valid).sum(1, keepdim=True) / n).clamp(min=1e-10).sqrt()
        x = (x - mean) / std * valid
        return (x, lengths, [x]) if return_layers else (x, lengths)


def build_arch(arch, seed=0, frames=None, freeze=True, small=False):
    """W0 of a baseline architecture, a pure function of (arch, seed, torch version). small: the tiny
    variant used by --smoke pipeline checks."""
    if arch == "fbank":
        return FbankFeatures()
    if arch in H2H:
        model = build_h2h(arch, seed, frames=frames, small=small)
        for p in model.parameters():
            p.requires_grad_(not freeze)
        return model
    g = torch.Generator().manual_seed(seed_of(seed, arch))
    with torch.random.fork_rng(devices=[]):  # torchaudio's constructors draw from the global RNG
        torch.manual_seed(seed_of(seed, arch))
        model = ({"hubert": HubertEncoder, "hubert_cnn": HubertEncoder, "hubert_mel": HubertMelEncoder,
                  "cpc": CPCEncoder, "tera": TeraEncoder,
                  "tera_s2": functools.partial(TeraEncoder, stack=2), "vit_s2": ViTFrameEncoder}[arch](small=small) if arch != "vit" else ViTEncoder(frames, small=small))
    model.init_weights(g)
    for p in model.parameters():
        p.requires_grad_(not freeze)
    return model
