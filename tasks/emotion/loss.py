"""Label-smoothed NLL for emotion.

CREMA-D gives only ~4 h of training audio and acted labels are soft (crowd raters agree
far from perfectly), so 10% of the target mass is spread uniformly over the classes.
Batches are class-balanced by the sampler, so no class weights.
"""
import torch.nn as nn


class SmoothedNLL(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, log_probs, target):
        nll = -log_probs.gather(1, target[:, None]).squeeze(1)
        return ((1 - self.smoothing) * nll - self.smoothing * log_probs.mean(dim=1)).mean()


def build_loss():
    return SmoothedNLL(0.1)
