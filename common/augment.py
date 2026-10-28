"""SpecAugment-style masking on normalised, padded batches (Park et al., 2019).

Masks are filled with 0 (the global mean after normalisation). Segment tasks should use
frequency masks only: a time mask can erase the very phone being classified.
"""
import torch


def spec_augment(feats, lengths, freq_masks=2, freq_width=15, time_masks=0, time_frac=0.05):
    b, t, d = feats.shape
    dev = feats.device
    lengths = lengths.to(dev)
    feats = feats.clone()
    chan = torch.arange(d, device=dev)[None, :]
    for _ in range(freq_masks):
        w = torch.randint(0, freq_width + 1, (b,), device=dev)
        f0 = (torch.rand(b, device=dev) * (80 - w)).long()  # filterbank channels only, never pitch channels
        feats.masked_fill_(((chan >= f0[:, None]) & (chan < (f0 + w)[:, None]))[:, None, :], 0.0)
    frame = torch.arange(t, device=dev)[None, :]
    for _ in range(time_masks):
        w = (torch.rand(b, device=dev) * time_frac * lengths.float()).long()
        t0 = (torch.rand(b, device=dev) * (lengths - w).clamp(min=1).float()).long()
        feats.masked_fill_(((frame >= t0[:, None]) & (frame < (t0 + w)[:, None]))[:, :, None], 0.0)
    return feats
