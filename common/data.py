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


class _Base(torch.utils.data.Dataset):
    def __init__(self, task, split, use_pitch=False, in_memory=False):
        self.meta = task_meta(task)
        self.store = FeatureStore(self.meta["sources"][split], in_memory)
        self.table = load_table(task, split)
        self.mean, self.std = global_norm()
        self.use_pitch = use_pitch

    @property
    def feat_dim(self):
        return 80 + 2 * self.use_pitch

    def features(self, utt, start, end):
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


def collate_spans(items):
    lengths = torch.tensor([len(x) for x, _ in items])
    feats = torch.zeros(len(items), int(lengths.max()), items[0][0].shape[1])
    for b, (x, _) in enumerate(items):
        feats[b, : len(x)] = torch.from_numpy(x)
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
