"""Decoded int16 waveforms for the waveform encoders (HuBERT, CPC), next to each split's features.

    python -m precompute.waveforms librispeech:train-clean-100 librispeech:dev-clean librispeech:test-clean

Writes data/features/<corpus>/<split>/wave.npy (int16, every utterance back to back, 16 kHz) and
wave_offsets.npy (int64, (rows, 2): first sample and sample count of each index.parquet row), in the
row order of index.parquet. Reads the same archives as precompute/features.py; the audio must
decode to exactly the sample count the index records. The compute nodes read only home, and the raw
archives live on /share6 (2026-11-03), so this runs on the login node.
"""
import argparse
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from .features import FEAT, READERS


def run(corpus, split):
    out = FEAT / corpus / split
    if (out / "wave_offsets.npy").exists():
        print(f"[{corpus}/{split}] already complete")
        return
    index = pq.read_table(out / "index.parquet").to_pandas()
    rows, groups, _ = READERS[corpus](split)
    assert [r["utt_id"] for r in rows] == index.utt_id.tolist(), "reader order differs from index.parquet"
    n = np.array([r["n_samples"] for r in rows], np.int64)
    offsets = np.stack([np.concatenate([[0], np.cumsum(n)[:-1]]), n], axis=1)
    wave = np.lib.format.open_memmap(out / "wave.npy.part", mode="w+", dtype=np.int16, shape=(int(n.sum()),))
    done, t0 = np.zeros(len(rows), bool), time.time()
    for k, (speaker, items) in enumerate(groups(set())):
        for i, x in items:
            assert len(x) == n[i], (rows[i]["utt_id"], len(x), n[i])
            wave[offsets[i, 0]:offsets[i, 0] + n[i]] = x
            done[i] = True
        if k % 20 == 0:
            print(f"  {k + 1} speakers, {done.sum()}/{len(rows)} utterances ({time.time() - t0:.0f}s)", flush=True)
    assert done.all(), f"{(~done).sum()} utterances missing"
    wave.flush()
    del wave
    (out / "wave.npy.part").rename(out / "wave.npy")
    np.save(out / "wave_offsets.npy", offsets)
    print(f"[{corpus}/{split}] {n.sum() / 16000 / 3600:.2f} h of int16 audio in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="corpus:split, e.g. librispeech:dev-clean")
    args = ap.parse_args()
    for spec in args.specs:
        corpus, _, split = spec.partition(":")
        run(corpus, split or "all")


if __name__ == "__main__":
    main()
