"""Encoder + pooling + MLP decoder for one task.

Decoder: Linear -> GELU -> Dropout repeated over `hidden`, then a Linear to the classes and
a (log-)softmax. It returns log-probabilities (numerically stable NLL training);
`.exp()` gives the softmax probabilities.

With cosine=True (AAM-softmax, speaker ID) the last hidden layer is a linear embedding and
the output layer returns cos(theta) between the L2-normalised embedding and each class's
L2-normalised weight; the softmax over the scaled, margin-adjusted cosines is taken in the
loss. Prediction is the arg-max either way.

Pooling: segment tasks average the encoder frames whose centres fall inside each
segment; utterance tasks use mean + standard deviation over all valid frames.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder.conformer import FRAME_OFFSET, SUBSAMPLING


class CosineLinear(nn.Module):
    """cos(theta) between L2-normalised inputs and L2-normalised class weights (no bias).
    Computed in fp32: bf16 cosines would add ~0.1 logit of noise at scale 30."""

    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(F.normalize(x.float(), dim=-1), F.normalize(self.weight.float(), dim=-1))


class MLPDecoder(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(256, 256), dropout=0.1, cosine=False):
        super().__init__()
        layers, d = [], in_dim
        for i, h in enumerate(hidden):
            layers.append(nn.Linear(d, h))
            if not (cosine and i == len(hidden) - 1):  # cosine: last hidden layer is the linear embedding
                layers += [nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)
        self.cosine = cosine
        self.out = CosineLinear(d, n_classes) if cosine else nn.Linear(d, n_classes)

    def forward(self, x):
        z = self.out(self.net(x))
        return z if self.cosine else F.log_softmax(z, dim=-1)


def encoder_span(start, end, enc_lengths):
    """Input-frame spans -> encoder frames whose centre (4j + 3) lies in [start, end); >= 1 frame."""
    s = torch.div(start - FRAME_OFFSET + SUBSAMPLING - 1, SUBSAMPLING, rounding_mode="floor")
    e = torch.div(end - FRAME_OFFSET + SUBSAMPLING - 1, SUBSAMPLING, rounding_mode="floor")
    s = torch.minimum(torch.clamp(s, min=0), enc_lengths - 1)
    e = torch.maximum(torch.minimum(e, enc_lengths), s + 1)
    return s, e


def segment_mean(h, batch, s, e):
    csum = F.pad(h.float().cumsum(dim=1), (0, 0, 1, 0))  # (B, T'+1, d)
    return (csum[batch, e] - csum[batch, s]) / (e - s).unsqueeze(1)


def mean_std(h, lengths):
    keep = (torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None]).unsqueeze(-1)
    h, n = h.float() * keep, lengths.clamp(min=1).unsqueeze(1).float()
    mean = h.sum(1) / n
    var = ((h - mean.unsqueeze(1)) ** 2 * keep).sum(1) / n
    return torch.cat([mean, (var + 1e-5).sqrt()], dim=-1)


class CTCHead(nn.Module):
    """SUPERB's phoneme-recognition head: a frame-wise linear map to the phones plus the CTC blank
    (the last index). With n_layers, the input is a learned softmax-weighted sum of the encoder's
    layer outputs (SUPERB's weighted sum), else the last layer."""

    def __init__(self, d, n_classes, n_layers=0):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers)) if n_layers else None
        self.out = nn.Linear(d, n_classes + 1)

    def forward(self, h, layers=None):
        if self.layer_weights is not None:
            w = torch.softmax(self.layer_weights.float(), 0)
            h = sum(wi * l.float() for wi, l in zip(w, layers))
        return F.log_softmax(self.out(h).float(), dim=-1)


class FrameHead(nn.Module):
    """CPC's phone classifier: one linear layer per 10 ms frame (on a learned weighted sum of the layers
    with n_layers, as CTCHead). Encoder frame j is read for label frame t when its centre is nearest:
    j = round((t - offset) / rate), with (rate, offset) = encoder.label_map in 10 ms frames."""

    def __init__(self, d, n_classes, n_layers=0):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers)) if n_layers else None
        self.out = nn.Linear(d, n_classes)

    def frames(self, h, lengths, label_lengths, rate, offset, layers=None):
        if self.layer_weights is not None:
            w = torch.softmax(self.layer_weights.float(), 0)
            h = sum(wi * l.float() for wi, l in zip(w, layers))
        t = torch.arange(int(label_lengths.max()), device=h.device)
        j = torch.floor((t - offset) / rate + 0.5).long().clamp(min=0)
        j = torch.minimum(j[None, :], (lengths.to(h.device) - 1).clamp(min=0)[:, None])  # (B, T)
        g = torch.gather(h.float(), 1, j[..., None].expand(-1, -1, h.shape[-1]))
        return g[t[None, :] < label_lengths.to(h.device)[:, None]]  # (frames, d), valid frames only

    def forward(self, x):
        return self.out(x)


def ctc_greedy(logp, lengths, blank):
    """Best path: arg-max per frame, repeats merged, blanks dropped -> list of label lists."""
    best = logp.argmax(-1).cpu().numpy()
    out = []
    for b, n in enumerate(lengths.cpu().numpy()):
        seq, prev = [], blank
        for t in best[b, :n]:
            if t != prev and t != blank:
                seq.append(int(t))
            prev = t
        out.append(seq)
    return out


class TaskModel(nn.Module):
    """Auxiliary objectives, active only in training; their summed loss and statistics are left
    in `self.aux_loss` / `self.aux_stats` for the trainer to add and log:
      anticollapse (common/anticollapse.py) on the encoder's block outputs (loss 0 when it only
                   monitors collapse);
      ssl          (common/ssl.py) masked reconstruction from a second, masked encoder pass on the
                   un-augmented features (`batch["feats_clean"]` when the trainer augments).
    For the trainer's geometry logging, every call also leaves the decoder's input vectors in
    `self.pooled`, and forward(batch, layers=True) leaves (block outputs, frame lengths) in `self.layers`."""

    def __init__(self, encoder, n_classes, kind, hidden=(256, 256), dropout=0.1, cosine=False, anticollapse=None,
                 ssl=None, pool="meanstd", layer_sum=False):
        """kind: segment (phone segments), utterance (one label per item; pool = meanstd (mean and std
        over frames, the default), mean (CPC_audio's speaker classifier) or cls (the first token, ViT)),
        or ctc (a label sequence per item through CTCHead; layer_sum = SUPERB's weighted layer sum)."""
        super().__init__()
        assert kind in ("segment", "utterance", "ctc", "frame") and pool in ("meanstd", "mean", "cls")
        self.encoder, self.kind, self.anticollapse, self.ssl, self.pool = encoder, kind, anticollapse, ssl, pool
        d = encoder.cfg.d_model
        self.ctc = kind == "ctc"
        self.layer_sum = layer_sum
        self.select_on = "accuracy" if kind == "frame" else "macro_f1"  # CPC reports frame accuracy
        if self.ctc:
            self.blank = n_classes
            self.decoder = CTCHead(d, n_classes, encoder.cfg.n_layers if layer_sum else 0)
        elif kind == "frame":  # one label per 10 ms frame (phone_cpc); encoder.label_map: (rate, offset)
            self.decoder = FrameHead(d, n_classes, encoder.cfg.n_layers if layer_sum else 0)
            self.label_map = getattr(encoder, "label_map", (4, 3))  # the Conformer: frame j reads 4j..4j+6
        else:
            in_dim = 2 * d if (kind == "utterance" and pool == "meanstd") else d
            self.decoder = MLPDecoder(in_dim, n_classes, hidden, dropout, cosine)
        self.aux_loss, self.aux_stats, self.pooled, self.layers, self.out_lengths = None, {}, None, None, None

    def forward(self, batch, layers=False):
        aux, stats, blocks = None, {}, None
        regularise = self.anticollapse is not None and self.training
        if regularise or layers or (self.kind in ("ctc", "frame") and self.layer_sum):
            h, lengths, blocks = self.encoder(batch["feats"], batch["lengths"], return_layers=True)
        else:
            h, lengths = self.encoder(batch["feats"], batch["lengths"])
        if regularise:
            aux, stats = self.anticollapse(blocks, lengths)
        if self.ssl is not None and self.training:
            rec, rec_stats = self.ssl(self.encoder, batch.get("feats_clean", batch["feats"]), batch["lengths"])
            aux, stats = (rec if aux is None else aux + rec), {**stats, **rec_stats}
        self.aux_loss, self.aux_stats = aux, stats
        if self.ctc:
            self.out_lengths, self.pooled, self.layers = lengths, None, ((blocks, lengths) if layers else None)
            return self.decoder(h, blocks)
        if self.kind == "frame":
            x = self.decoder.frames(h, lengths, batch["label_lengths"], *self.label_map, layers=blocks)
            self.pooled, self.layers = x[::16].detach(), ((blocks, lengths) if layers else None)
            return self.decoder(x)
        if self.kind == "segment":
            b = batch["seg_batch"]
            s, e = encoder_span(batch["seg_start"], batch["seg_end"], lengths[b])
            pooled = segment_mean(h, b, s, e)
        elif self.pool == "cls":
            pooled = h[:, 0].float()
        elif self.pool == "mean":
            pooled = mean_std(h, lengths)[:, : h.shape[-1]]
        else:
            pooled = mean_std(h, lengths)
        self.pooled, self.layers = pooled.detach(), ((blocks, lengths) if layers else None)
        return self.decoder(pooled)

    def ctc_loss(self, logp, batch):
        """CTC over the batch's phone sequences (targets concatenated, target_lengths per item)."""
        return F.ctc_loss(logp.transpose(0, 1), batch["targets"], self.out_lengths.clamp(max=logp.shape[1]),
                          batch["target_lengths"], blank=self.blank, zero_infinity=True)
