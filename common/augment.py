"""SpecAugment-style masking on normalised, padded batches (Park et al., 2019).

Masks are filled with 0 (the global mean after normalisation). Segment tasks should use
frequency masks only: a time mask can erase the very phone being classified.
"""
import torch


def spec_augment(feats, lengths, freq_masks=2, freq_width=15, time_masks=0, time_frac=0.05):
    b, t, d = feats.shape
    feats = feats.clone()
    for _ in range(freq_masks):
        w = torch.randint(0, freq_width + 1, (b,))
        f0 = (torch.rand(b) * (80 - w)).long()  # mask filterbank channels only, never pitch channels
        idx = torch.arange(d)[None, :]
        feats.masked_fill_(((idx >= f0[:, None]) & (idx < (f0 + w)[:, None]))[:, None, :].to(feats.device), 0.0)
    for _ in range(time_masks):
        w = (torch.rand(b) * time_frac * lengths.float()).long()
        t0 = (torch.rand(b) * (lengths - w).clamp(min=1).float()).long()
        idx = torch.arange(t)[None, :]
        feats.masked_fill_(((idx >= t0[:, None]) & (idx < (t0 + w)[:, None]))[:, :, None].to(feats.device), 0.0)
    return feats
