"""HuBERT's first-iteration targets for the self-supervised builds (the user, 2026-11-03): k-means on
MFCC features of LibriSpeech train-clean-100, one cluster id per 10 ms frame.

    python -m precompute.kmeans_targets            # -> data/features/librispeech/train-clean-100/km100_mfcc.npy

As in HuBERT's recipe (Hsu et al., 2021): 13 MFCCs with their first and second differences (39 values
per frame), k-means with 100 clusters fitted on 10% of the utterances (mini-batch k-means), then every
frame labelled with its nearest centroid. The MFCCs are the DCT-II of our 80-bin Kaldi log-mel frames
(fbank.npy), so they share the frames of every other feature; Kaldi's own MFCCs use 23 mel bins. Labels
are int16, aligned with fbank.npy; encoders with 20 ms frames read every second label.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "features" / "librispeech" / "train-clean-100"
K, N_MFCC, FIT_SHARE, SEED = 100, 13, 0.10, 1234


def deltas(x):
    """Regression deltas over +-2 frames (Kaldi/HTK), edges repeated."""
    p = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return (2 * (p[4:] - p[:-4]) + (p[3:-1] - p[1:-3])) / 10.0


def mfcc39(fb):
    c = dct(fb.astype(np.float32), type=2, axis=1, norm="ortho")[:, :N_MFCC]
    d = deltas(c)
    return np.concatenate([c, d, deltas(d)], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", default=str(SOURCE))
    args = p.parse_args()
    from sklearn.cluster import MiniBatchKMeans
    src = Path(args.source)
    fb = np.load(src / "fbank.npy", mmap_mode="r")
    idx = pq.read_table(src / "index.parquet", columns=["offset", "n_frames"]).to_pandas()
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    fit_rows = rng.choice(len(idx), int(FIT_SHARE * len(idx)), replace=False)
    sample = np.concatenate([mfcc39(fb[o:o + n]) for o, n in zip(idx.offset.to_numpy()[fit_rows],
                                                                   idx.n_frames.to_numpy()[fit_rows])])
    print(f"fitting k-means on {len(sample):,} frames of {len(fit_rows)} utterances", flush=True)
    km = MiniBatchKMeans(n_clusters=K, batch_size=10000, max_iter=100, n_init=20, max_no_improvement=100,
                         init="k-means++", random_state=SEED, compute_labels=False).fit(sample)
    print(f"fitted in {time.time() - t0:.0f}s, inertia per frame {km.inertia_ / len(sample):.3f}", flush=True)
    labels = np.lib.format.open_memmap(src / "km100_mfcc.npy.part", mode="w+", dtype=np.int16, shape=(len(fb),))
    for i, (o, n) in enumerate(zip(idx.offset.to_numpy(), idx.n_frames.to_numpy())):
        labels[o:o + n] = km.predict(mfcc39(fb[o:o + n]))
        if i % 5000 == 0:
            print(f"  labelled {i}/{len(idx)} utterances ({time.time() - t0:.0f}s)", flush=True)
    labels.flush()
    del labels
    (src / "km100_mfcc.npy.part").rename(src / "km100_mfcc.npy")
    np.save(src / "km100_mfcc_centroids.npy", km.cluster_centers_.astype(np.float32))
    (src / "km100_mfcc.json").write_text(json.dumps({"k": K, "features": "13 MFCC (DCT of 80-bin log-mel) + d + dd",
                                                     "fit_utterances": int(len(fit_rows)), "fit_frames": int(len(sample)),
                                                     "seed": SEED, "seconds": round(time.time() - t0)}, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
