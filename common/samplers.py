"""Batch samplers that keep speaker, session and class structure out of the batches.

Plain Python (no torch import) so they can be audited cheaply; pass an instance to
DataLoader(batch_sampler=...). Call set_epoch(e) before each epoch for a fresh order.

Why they matter here: the LibriSpeech archive is stored speaker by speaker, so reading it
in order (or shuffling inside a small buffer) yields batches from one or two speakers.
"""
import numpy as np


class BucketBatchSampler:
    """Every item once per epoch, in batches under a padded-frame budget.

    Items are permuted over the whole split first, then sorted by length only inside
    random pools of ~`pool` batches, so padding stays low without grouping by speaker.
    """

    def __init__(self, lengths, max_frames, seed=0, pool=50, shuffle=True):
        self.lengths = np.asarray(lengths)
        self.max_frames, self.seed, self.pool, self.shuffle = max_frames, seed, pool, shuffle
        if self.lengths.max() > max_frames:
            raise ValueError(f"an item has {self.lengths.max()} frames > max_frames={max_frames}")
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def batches(self):
        rng = np.random.default_rng([self.seed, self.epoch])  # seed + epoch would give seed s+1 the orders of seed s, shifted
        order = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))
        per_batch = max(1, int(self.max_frames // max(1.0, self.lengths.mean())))
        out = []
        for chunk in np.array_split(order, max(1, len(order) // (self.pool * per_batch))):
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batch, longest = [], 0
            for i in chunk:
                if batch and max(longest, self.lengths[i]) * (len(batch) + 1) > self.max_frames:
                    out.append(batch)
                    batch, longest = [], 0
                batch.append(int(i))
                longest = max(longest, self.lengths[i])
            if batch:
                out.append(batch)
        if self.shuffle:
            rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return len(self.batches())


class ClassBalancedBatchSampler:
    """Batches of `per_class` items from each of `classes_per_batch` classes.

    With classes_per_batch == n_classes every batch is exactly balanced (emotion,
    intonation). With fewer (speaker ID: P speakers x K crops) classes are dealt from a
    reshuffled deck so each appears equally often. Items come from per-class queues that
    are reshuffled when exhausted: minority classes are oversampled, majority classes are
    covered over successive epochs. An epoch is `n_batches` (default: N / batch size).
    """

    def __init__(self, labels, classes_per_batch, per_class, seed=0, n_batches=None):
        self.labels = np.asarray(labels)
        self.classes = np.unique(self.labels)
        if classes_per_batch > len(self.classes):
            raise ValueError("classes_per_batch exceeds the number of classes")
        self.members = {c: np.flatnonzero(self.labels == c) for c in self.classes}
        self.cpb, self.per_class, self.seed = classes_per_batch, per_class, seed
        self.n_batches = n_batches or max(1, len(self.labels) // (classes_per_batch * per_class))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def batches(self):
        rng = np.random.default_rng([self.seed, self.epoch])  # seed + epoch would give seed s+1 the orders of seed s, shifted
        queues = {c: list(rng.permutation(m)) for c, m in self.members.items()}
        deck = []
        out = []
        for _ in range(self.n_batches):
            if len(deck) < self.cpb:
                deck += list(rng.permutation(self.classes))
            chosen, rest = [], []
            for c in deck:  # first cpb distinct classes; repeats wait for a later batch
                (chosen if len(chosen) < self.cpb and c not in chosen else rest).append(c)
            deck = rest
            batch = []
            for c in chosen:
                for _ in range(self.per_class):
                    if not queues[c]:
                        queues[c] = list(rng.permutation(self.members[c]))
                    batch.append(int(queues[c].pop()))
            out.append(batch)
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return self.n_batches
