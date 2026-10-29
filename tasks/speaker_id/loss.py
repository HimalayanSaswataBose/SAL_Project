"""Additive angular margin softmax (AAM-softmax / ArcFace; Deng et al., 2019) for speaker ID.

The decoder returns cos(theta_j) between the L2-normalised utterance embedding and each
speaker's L2-normalised weight vector. Training takes a softmax over s * cos(theta_y + m)
for the true speaker and s * cos(theta_j) for the rest, so an utterance must sit at least
m radians closer to its own speaker than plain softmax requires: tighter, better-separated
speaker clusters. Prediction is the nearest speaker by cosine, with no margin.

m = 0.2 rad and s = 30 follow ECAPA-TDNN. Because the encoder starts from random weights,
the margin ramps linearly from 0 over the first `margin_warmup` training steps. P x K
batches already give every speaker equal weight, so there are no class weights.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    def __init__(self, margin=0.2, scale=30.0, margin_warmup=2000):
        super().__init__()
        self.margin, self.scale, self.warmup = margin, scale, margin_warmup
        self.steps = 0  # training steps seen (dev/test losses are computed in eval mode and not counted)

    def current_margin(self):
        return self.margin * min(1.0, self.steps / self.warmup) if self.warmup else self.margin

    def forward(self, cosine, target):
        m = self.current_margin()
        if self.training:
            self.steps += 1
        cos = cosine.clamp(-1 + 1e-6, 1 - 1e-6)
        sin = (1 - cos ** 2).sqrt()
        cos_margin = cos * math.cos(m) - sin * math.sin(m)  # cos(theta + m)
        # Beyond theta = pi - m, cos(theta + m) would start rising again; use a linear penalty there.
        cos_margin = torch.where(cos > math.cos(math.pi - m), cos_margin, cos - math.sin(math.pi - m) * m)
        is_target = F.one_hot(target, cos.shape[1]).bool()
        return F.cross_entropy(self.scale * torch.where(is_target, cos_margin, cos), target)


def build_loss():
    return AAMSoftmax(margin=0.2, scale=30.0, margin_warmup=2000)
