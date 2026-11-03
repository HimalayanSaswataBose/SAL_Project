"""Effective rank (Roy & Vetterli, 2007): exp of the entropy of the normalised singular values.

It equals k when k directions carry equal variance and the rest none, so it reads as "how many
dimensions are really used". The trainer logs it every epoch for the vectors the decoder sees,
for every encoder block's frames, and for every LoRA update dW = B A.
"""
import torch

from common.lora import lora_modules


def effective_rank(singular_values):
    s = singular_values.double().clamp(min=0)
    if s.sum() <= 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


class Spectrum:
    """Streams row vectors; gives the effective rank of their mean-centred matrix. Accumulates in
    fp32 around the first batch's mean, which keeps precision when the vectors share a large
    common component (e.g. frame cosine ~0.8 under VICReg)."""

    def __init__(self):
        self.n, self.ref, self.sum, self.gram = 0, None, None, None

    @torch.no_grad()
    def update(self, x):
        x = x.detach().float().reshape(-1, x.shape[-1])
        if not len(x):
            return
        if self.ref is None:
            self.ref = x.mean(0)
            self.sum, self.gram = torch.zeros_like(self.ref), x.new_zeros(x.shape[1], x.shape[1])
        x = x - self.ref
        self.n += len(x)
        self.sum += x.sum(0)
        self.gram += x.T @ x

    def effective_rank(self):
        if self.n < 2:
            return None
        mean = self.sum / self.n
        cov = (self.gram / self.n - torch.outer(mean, mean)).double().cpu()  # see lora_effective_ranks
        return effective_rank(torch.linalg.eigvalsh(cov).clamp(min=0).sqrt())


@torch.no_grad()
def lora_effective_ranks(model):
    """{module name: effective rank of dW = B A} (0 while B is still zero). The singular values of
    B A are those of the small core R_B R_A^T from the QR factors B = Q_B R_B, A^T = Q_A R_A.
    All decompositions run on the CPU (~1 s per epoch): on the GPU, cuSOLVER creates its handle on
    first use, and that fails (CUSOLVER_STATUS_INTERNAL_ERROR) when another run on the same GPU holds
    most of its memory, which killed a pilot run at its first epoch end."""
    out = {}
    for name, m in lora_modules(model).items():
        B, A = m.lora_B.detach().double().cpu(), m.lora_A.detach().double().cpu()
        B, A = B.reshape(B.shape[0], -1), A.reshape(A.shape[0], -1)  # conv LoRA: (out, r, 1), (r, in, k)
        rb = torch.linalg.qr(B)[1]
        ra = torch.linalg.qr(A.T)[1]
        out[name] = effective_rank(torch.linalg.svdvals(rb @ ra.T))
    return out
