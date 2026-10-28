"""Plain NLL for intonation: the sampler already balances fall / level / rise in every batch,
so class weights would double-correct. Dev and test keep the natural distribution and are
scored by macro-F1."""
import torch.nn as nn


def build_loss():
    return nn.NLLLoss()
