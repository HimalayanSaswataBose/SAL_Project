"""Anti-collapse regularisers on encoder frames: VICReg (Bardes et al., 2022) and uniformity
(Wang & Isola, 2020).

A frozen random Conformer smooths frames over time: with the standard init, by block 16 the
frames of an utterance are ~99% identical (cosine) and a linear probe drops to chance. These
terms, added to the task loss, push the adapted encoder away from that:

  variance    VICReg hinge mean_d relu(gamma - std_d), with std taken over frames *centred per
              utterance*, so it targets temporal (rank) collapse; differences between utterances
              (speaker, channel) cannot satisfy it. Block outputs are LayerNorm-ed (per-frame
              energy fixed), so gamma = 0.5 asks for a moderate temporal spread, not orthogonality.
  covariance  VICReg: sum of squared off-diagonal covariances / d (dimensional collapse).
  uniformity  log E exp(-t ||z_i - z_j||^2) over L2-normalised frames (optional, off by default).

Applied to several blocks (deep supervision), so adapters in early blocks get a direct signal
instead of one passed back through collapsed layers. The invariance term of VICReg needs two
augmented views per input (2x compute) and is not used here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def default_layers(n_layers):
    """Quarter-depth blocks, e.g. 16 -> (4, 8, 12, 16), 7 -> (2, 4, 5, 7)."""
    return tuple(sorted({max(1, round(n_layers * k / 4)) for k in range(1, 5)}))


class AntiCollapse(nn.Module):
    def __init__(self, layers, weight=1.0, var_weight=1.0, cov_weight=0.04, unif_weight=0.0, gamma=0.5,
                 max_frames=4096, unif_frames=1024, unif_t=2.0):
        super().__init__()
        self.layers, self.weight = tuple(layers), weight
        self.var_weight, self.cov_weight, self.unif_weight = var_weight, cov_weight, unif_weight
        self.gamma, self.max_frames, self.unif_frames, self.unif_t = gamma, max_frames, unif_frames, unif_t

    def forward(self, layer_outputs, lengths):
        """layer_outputs: list of (B, T', d) block outputs; lengths: (B,) valid encoder frames."""
        keep = torch.arange(layer_outputs[0].shape[1], device=lengths.device)[None, :] < lengths[:, None]
        n = keep.sum(1, keepdim=True).clamp(min=1)
        total, stats = 0.0, {}
        for l in self.layers:
            h = layer_outputs[l - 1].float()
            mean = (h * keep[..., None]).sum(1, keepdim=True) / n[..., None]
            frames, centred = h[keep], (h - mean)[keep]  # (N, d), N = all valid frames in the batch
            if len(frames) > self.max_frames:
                pick = torch.randperm(len(frames), device=frames.device)[: self.max_frames]
                frames, centred = frames[pick], centred[pick]
            d = centred.shape[1]
            std = (centred.var(dim=0) + 1e-4).sqrt()
            var_loss = F.relu(self.gamma - std).mean()
            cov = centred.T @ centred / (len(centred) - 1)
            cov_loss = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d
            loss = self.var_weight * var_loss + self.cov_weight * cov_loss
            if self.unif_weight:
                z = F.normalize(frames[: self.unif_frames], dim=-1)
                unif = torch.pdist(z).pow(2).mul(-self.unif_t).exp().mean().log()
                loss = loss + self.unif_weight * unif
            total = total + loss
            with torch.no_grad():  # collapse monitor: mean cosine between frames of the same utterance
                z = F.normalize(h, dim=-1) * keep[..., None]
                s = z.sum(1)
                frame_cos = ((s.pow(2).sum(-1) - n.squeeze(1)) / (n.squeeze(1) * (n.squeeze(1) - 1)).clamp(min=1)).mean()
            stats[f"b{l}_std"], stats[f"b{l}_cos"] = float(std.mean()), float(frame_cos)
        return self.weight * total / len(self.layers), stats
