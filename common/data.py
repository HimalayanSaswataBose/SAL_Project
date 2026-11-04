"""Datasets over the precomputed features (data/features) and task tables (data/tasks).

Two item types:
  SpanDataset     one label per span (utterance, phrase or clip): intonation, emotion, speaker_id
  SegmentDataset  one item per utterance carrying all its labelled phone segments:
                  phoneme, place_manner (the encoder sees the full utterance as context)

Every task is normalised with the same global mean/std (LibriSpeech train-clean-100), so the
shared frozen encoder always receives one input distribution. use_pitch appends two
channels: log-F0 relative to the item's voiced mean (interpolated through unvoiced frames)
and a voicing flag, likewise standardised with fixed constants (PITCH_MEAN, PITCH_STD).
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
FEAT, TASKS = ROOT / "data" / "features", ROOT / "data" / "tasks"
NORM_SOURCE = "librispeech/train-clean-100"


def task_meta(task):
    return json.loads((TASKS / task / "meta.json").read_text())


def load_table(task, split):
    with np.load(TASKS / task / f"{split}.npz") as z:
        return {k: z[k] for k in z.files}


class FeatureStore:
    def __init__(self, source, in_memory=False):
        d = FEAT / source
        mode = None if in_memory else "r"
        self.fbank = np.load(d / "fbank.npy", mmap_mode=mode)
        self.pitch = np.load(d / "pitch.npy", mmap_mode=mode)
        idx = pq.read_table(d / "index.parquet", columns=["utt_id", "speaker", "offset", "n_frames"])
        self.utt_id, self.speaker = idx["utt_id"].to_numpy(), idx["speaker"].to_numpy()
        self.offset, self.n_frames = idx["offset"].to_numpy(), idx["n_frames"].to_numpy()

    def span(self, utt, start, end):
        o = self.offset[utt]
        return self.fbank[o + start:o + end], self.pitch[o + start:o + end]


class WaveStore:
    """int16 waveforms of a split (precompute/waveforms.py), rows aligned with index.parquet."""

    def __init__(self, source):
        d = FEAT / source
        self.wave = np.load(d / "wave.npy", mmap_mode="r")
        self.offsets = np.load(d / "wave_offsets.npy")

    def span(self, utt, start, end):
        """Samples [start, end) of row `utt` (clipped to the utterance), as float32 in [-1, 1)."""
        o, n = self.offsets[utt]
        return self.wave[o + start:o + min(end, n)].astype(np.float32) / 32768.0


def global_norm():
    stats = json.loads((FEAT / NORM_SOURCE / "stats.json").read_text())
    return np.asarray(stats["mean"], np.float32), np.asarray(stats["std"], np.float32)


# log-F0 (relative to the item's voiced mean) and voicing over 775k frames of 3000 random
# intonation train phrases (train-clean-100): mean -0.005 / 0.619, std 0.182 / 0.486.
PITCH_MEAN = np.array([0.0, 0.62], np.float32)
PITCH_STD = np.array([0.18, 0.49], np.float32)


def pitch_channels(p):
    f0 = p[:, 0].astype(np.float32)
    voiced = np.flatnonzero(f0 > 0)
    out = np.zeros((len(f0), 2), np.float32)
    if len(voiced):
        logf0 = np.log(f0[voiced])
        out[:, 0] = np.interp(np.arange(len(f0)), voiced, logf0 - logf0.mean())
        out[voiced, 1] = 1.0
    return (out - PITCH_MEAN) / PITCH_STD


HOP = 160  # samples per 10 ms frame: a span of frames [s, e) is samples [160 s, 160 e)


class _Base(torch.utils.data.Dataset):
    """input = "fbank" (normalised log-mel, + pitch with use_pitch) or "wave" (the samples of the same
    frame span, for the waveform encoders); spans and crops are always given in 10 ms frames."""

    def __init__(self, task, split, use_pitch=False, in_memory=False, input="fbank"):
        self.meta = task_meta(task)
        self.store = FeatureStore(self.meta["sources"][split], in_memory)
        self.table = load_table(task, split)
        self.mean, self.std = global_norm()
        self.use_pitch, self.input = use_pitch, input
        self.waves = WaveStore(self.meta["sources"][split]) if input == "wave" else None

    @property
    def feat_dim(self):
        return 1 if self.input == "wave" else 80 + 2 * self.use_pitch

    def features(self, utt, start, end):
        if self.waves is not None:
            return self.waves.span(utt, HOP * start, HOP * end)
        fb, p = self.store.span(utt, start, end)
        x = (fb.astype(np.float32) - self.mean) / self.std
        return np.concatenate([x, pitch_channels(p)], axis=1) if self.use_pitch else x


class SpanDataset(_Base):
    """Rows (utt, start, end, label). `crop` (frames) takes a random window when training."""

    def __init__(self, task, split, label_key="label", crop=None, train=False, **kw):
        super().__init__(task, split, **kw)
        self.utt, self.start, self.end = (self.table[k] for k in ("utt", "start", "end"))
        self.labels = self.table[label_key].astype(np.int64)
        self.crop, self.train = crop, train
        self._rng, self._rng_seed = None, None

    def rng(self):
        """Per-worker generator: torch gives every DataLoader worker (and epoch) its own seed."""
        seed = torch.initial_seed() % 2 ** 32
        if seed != self._rng_seed:
            self._rng, self._rng_seed = np.random.default_rng(seed), seed
        return self._rng

    def __len__(self):
        return len(self.utt)

    def lengths(self):
        n = self.end - self.start
        return np.minimum(n, self.crop) if self.crop else n

    def __getitem__(self, i):
        s, e = int(self.start[i]), int(self.end[i])
        if self.crop and e - s > self.crop:
            s = s + int(self.rng().integers(0, e - s - self.crop + 1)) if self.train else s + (e - s - self.crop) // 2
            e = s + self.crop
        return self.features(self.utt[i], s, e), self.labels[i]


def padded(xs):
    """(B, T, C) features or (B, S) waveforms, zero-padded, and their lengths."""
    lengths = torch.tensor([len(x) for x in xs])
    out = torch.zeros(len(xs), int(lengths.max()), *xs[0].shape[1:])
    for b, x in enumerate(xs):
        out[b, : len(x)] = torch.from_numpy(np.ascontiguousarray(x))
    return out, lengths


def collate_spans(items):
    feats, lengths = padded([x for x, _ in items])
    return {"feats": feats, "lengths": lengths, "labels": torch.tensor([y for _, y in items])}


class SegmentDataset(_Base):
    """Items are utterances; each carries the (start, end, label) of its kept segments."""

    def __init__(self, task, split, label_key="label", segment_mask=None, **kw):
        super().__init__(task, split, **kw)
        t = self.table
        keep = np.ones(len(t["utt"]), bool) if segment_mask is None else segment_mask(t)
        utt, start, end = t["utt"][keep], t["start"][keep], t["end"][keep]
        labels = t[label_key][keep].astype(np.int64)
        self.labels = labels
        self.utts, first = np.unique(utt, return_index=True)
        bounds = np.append(first, len(utt))
        self.segs = [(start[a:b], end[a:b], labels[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]

    def __len__(self):
        return len(self.utts)

    def lengths(self):
        return self.store.n_frames[self.utts]

    def __getitem__(self, i):
        u = self.utts[i]
        return self.features(u, 0, int(self.store.n_frames[u])), self.segs[i]


def collate_segments(items):
    lengths = torch.tensor([len(x) for x, _ in items])
    feats = torch.zeros(len(items), int(lengths.max()), items[0][0].shape[1])
    seg_b, seg_s, seg_e, seg_y = [], [], [], []
    for b, (x, (s, e, y)) in enumerate(items):
        feats[b, : len(x)] = torch.from_numpy(x)
        seg_b.append(np.full(len(y), b))
        seg_s.append(s)
        seg_e.append(e)
        seg_y.append(y)
    cat = lambda xs: torch.from_numpy(np.concatenate(xs).astype(np.int64))
    return {"feats": feats, "lengths": lengths, "seg_batch": cat(seg_b), "seg_start": cat(seg_s),
            "seg_end": cat(seg_e), "labels": cat(seg_y)}


class CTCDataset(_Base):
    """Whole utterances with their phone sequence (task phoneme_ctc: phones, phone_offsets)."""

    def __init__(self, task, split, **kw):
        super().__init__(task, split, **kw)
        t = self.table
        self.utt, self.end = t["utt"], t["end"]
        self.seqs = np.split(t["phones"].astype(np.int64), t["phone_offsets"][1:-1])
        self.labels = np.zeros(len(self.utt), np.int64)  # no per-item class: the trainer scores PER

    def __len__(self):
        return len(self.utt)

    def lengths(self):
        return self.end.astype(np.int64)

    def __getitem__(self, i):
        return self.features(self.utt[i], 0, int(self.end[i])), self.seqs[i]


def collate_ctc(items):
    feats, lengths = padded([x for x, _ in items])
    seqs = [y for _, y in items]
    return {"feats": feats, "lengths": lengths, "targets": torch.from_numpy(np.concatenate(seqs)),
            "target_lengths": torch.tensor([len(y) for y in seqs]), "labels": torch.zeros(len(items), dtype=torch.long)}


class FrameDataset(SpanDataset):
    """Rows (utt, start, end) with one label per 10 ms frame (task phone_cpc: frame_labels, label_offsets);
    `crop` takes a random window of the row when training, as SpanDataset."""

    def __init__(self, task, split, **kw):
        super().__init__(task, split, **kw)
        t = self.table
        self.frame_labels, self.offsets = t["frame_labels"].astype(np.int64), t["label_offsets"]

    def __getitem__(self, i):
        s0, s, e = int(self.start[i]), int(self.start[i]), int(self.end[i])
        if self.crop and e - s > self.crop:
            s = s + int(self.rng().integers(0, e - s - self.crop + 1)) if self.train else s + (e - s - self.crop) // 2
            e = s + self.crop
        o = int(self.offsets[i]) + s - s0
        return self.features(self.utt[i], s, e), self.frame_labels[o:o + e - s]


def collate_frames(items):
    feats, lengths = padded([x for x, _ in items])
    labels = [y for _, y in items]
    return {"feats": feats, "lengths": lengths, "labels": torch.from_numpy(np.concatenate(labels)),
            "label_lengths": torch.tensor([len(y) for y in labels])}
