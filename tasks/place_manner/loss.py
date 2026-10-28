"""Class-weighted NLL for place / manner / voicing (weights count^-0.5, mean 1).

Manner is dominated by vowels and place by alveolars, and segment batches cannot be
class-balanced, so the imbalance is handled in the loss.
"""
import torch.nn as nn

from common.cli import class_weights


def build_loss(train_labels, n_classes):
    return nn.NLLLoss(weight=class_weights(train_labels, n_classes))
