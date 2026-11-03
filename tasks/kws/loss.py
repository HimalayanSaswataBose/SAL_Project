"""Label-smoothed NLL (0.1) for keyword spotting, as the Keyword Transformer (Berg et al., 2021)."""
from tasks.emotion.loss import SmoothedNLL


def build_loss():
    return SmoothedNLL(0.1)
