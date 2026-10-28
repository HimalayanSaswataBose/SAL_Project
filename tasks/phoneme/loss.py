"""Class-weighted NLL for phoneme identification.

Phones are heavily imbalanced (AH 354k vs ZH 1.6k training segments), and segments are
batched by utterance, so batches cannot be class-balanced. Each class is weighted by
count^-0.5, normalised to mean 1.
"""
import torch.nn as nn

from common.cli import class_weights


def build_loss(train_labels, n_classes):
    return nn.NLLLoss(weight=class_weights(train_labels, n_classes))
