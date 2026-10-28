"""Masked acoustic reconstruction (Mockingjay / TERA style) as an auxiliary self-supervised loss.

During training a second forward pass sees the same utterances with ~mask_prob of the 40 ms
encoder frames hidden (spans of `span` frames, set to the global mean, i.e. 0 after
normalisation). A small head predicts, from each masked encoder frame, the 4 original 10 ms
log-mel frames it stands for; the loss is L1 over masked frames only. Its gradient reaches only
the encoder's trainable weights (LoRA, or every weight at full rank) and this head; the task
decoder never sees it, and the task loss still uses the unmasked pass.

Not CTC: CTC needs a transcript per utterance, so it is supervised (for the phoneme task it
would repeat the phone labels) and unavailable for emotion or speaker ID.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder.conformer import SUBSAMPLING, output_lengths


class MaskedReconstruction(nn.Module):
    def __init__(self, d_model, n_mels=80, mask_prob=0.15, span=3, weight=1.0, hidden=256):
        super().__init__()
        self.n_mels, self.mask_prob, self.span, self.weight = n_mels, mask_prob, span, weight
        self.head = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(),
                                  nn.Linear(hidden, SUBSAMPLING * n_mels))

    def span_mask(self, enc_lengths, t_enc):
        """(B, T') bool: about mask_prob of each utterance's valid encoder frames, in spans."""
        dev = enc_lengths.device
        n_spans = (enc_lengths.float() * self.mask_prob / self.span).round().clamp(min=1).long()
        room = (enc_lengths - self.span).clamp(min=1)
        starts = (torch.rand(len(enc_lengths), int(n_spans.max()), device=dev) * room[:, None]).long()
        used = torch.arange(starts.shape[1], device=dev)[None, :] < n_spans[:, None]
        frame = torch.arange(t_enc, device=dev)[None, None, :]
        hit = (frame >= starts[..., None]) & (frame < starts[..., None] + self.span) & used[..., None]
        return hit.any(1) & (frame[0] < enc_lengths[:, None])

    def forward(self, encoder, feats, lengths):
        """feats: clean normalised features (B, T, >=80). Returns (weighted loss, stats)."""
        enc_lengths = output_lengths(lengths)
        t_enc = int(enc_lengths.max())
        mask = self.span_mask(enc_lengths, t_enc)
        hidden_frames = mask.repeat_interleave(SUBSAMPLING, dim=1)  # input frames 0 .. 4T'-1
        masked = feats.clone()
        masked[:, : hidden_frames.shape[1]][hidden_frames] = 0.0
        h, _ = encoder(masked, lengths)
        pred = self.head(h[:, :t_enc][mask]).float()
        target = feats[:, : SUBSAMPLING * t_enc, : self.n_mels].reshape(
            len(feats), t_enc, SUBSAMPLING * self.n_mels)[mask].float()
        l1 = F.l1_loss(pred, target)
        return self.weight * l1, {"rec_l1": float(l1), "mask_frac": float(mask.sum() / enc_lengths.sum())}
