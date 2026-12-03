"""Package the test sets of every task in the paper as a self-contained folder (FLAC audio + labels), for the public
Google Drive copy the course asks for (the user, 2026-12-03). CPU only.

    python -m inference.make_testset OUT_DIR

OUT_DIR/
  README.md                         what is inside, sources and licences
  norm/stats.json                   LibriSpeech train-clean-100 log-mel mean/std (every model's input normalisation)
  corpora/<corpus>/audio/NNNNNN.flac  16 kHz int16 audio, one file per row of index.parquet (lossless)
  corpora/<corpus>/index.parquet    utt_id, speaker, duration, n_samples, n_frames, offset, task-specific columns
  corpora/<corpus>/pitch.npy        float16 (frames, 2): [F0 Hz, voicing] per 10 ms frame, as used in training
                                    (Praat, per-speaker pitch range over the whole corpus: not recomputable from
                                    the test audio alone)
  tasks/<task>/meta.json            classes and split rules
  tasks/<task>/<split>.npz          the split table (utt -> row of the corpus index, start/end in 10 ms frames,
                                    labels), exactly as in training
  tasks/<task>/<split>.csv          the same, human-readable (file, start/end seconds, label name)

inference/evaluate.py rebuilds the model inputs from this folder (log-mel from the FLAC audio, bit-identical to the
training features) and scores a checkpoint with the training code's own evaluate().
"""
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
FEAT = Path.home() / "SAL_Project/data/features"          # the node-readable copy of data/features
TASKS = ROOT / "data" / "tasks"
# (task, split) of every test set the paper reports
SPLITS = [("phoneme_ctc", "test"), ("phoneme", "test"), ("speaker_cpc", "test"), ("speaker_cpc", "test_utt"),
          ("speaker_id", "test"), ("emotion_random", "test"), ("emotion", "test"), ("kws", "test")]
SOURCES = {"librispeech": "LibriSpeech (CC BY 4.0), https://www.openslr.org/12; phone labels from the MFA alignments "
                          "https://huggingface.co/datasets/anyspeech/librispeech_MFA_alignments",
           "cremad": "CREMA-D (Open Database License), https://github.com/CheyneyComputerScience/CREMA-D",
           "speech_commands": "Speech Commands v0.02 (CC BY 4.0), "
                              "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"}


def main(out):
    out = Path(out)
    tables, metas = {}, {}
    used = defaultdict(set)                                   # corpus -> rows of its index used by any test split
    for task, split in SPLITS:
        meta = json.loads((TASKS / task / "meta.json").read_text())
        with np.load(TASKS / task / f"{split}.npz") as z:
            t = {k: z[k] for k in z.files}
        tables[task, split], metas[task] = t, meta
        used[meta["sources"][split]].update(np.unique(t["utt"]).tolist())
    remap = {}
    for corpus, rows in sorted(used.items()):
        rows = np.array(sorted(rows))
        src = FEAT / corpus
        idx = pd.read_parquet(src / "index.parquet").iloc[rows].reset_index(drop=True)
        wave = np.load(src / "wave.npy", mmap_mode="r")
        woff = np.load(src / "wave_offsets.npy")
        pitch = np.load(src / "pitch.npy", mmap_mode="r")
        d = out / "corpora" / corpus
        (d / "audio").mkdir(parents=True, exist_ok=True)
        offset, offsets = 0, []
        for i, r in enumerate(rows):
            o, n = woff[r]
            sf.write(d / "audio" / f"{i:06d}.flac", np.asarray(wave[o:o + n]), 16000, subtype="PCM_16")
            nf = int(idx.loc[i, "n_frames"])
            offsets.append(offset)
            offset += nf
        old_off = pd.read_parquet(src / "index.parquet", columns=["offset", "n_frames"]).to_numpy()[rows]
        new_pitch = np.concatenate([np.asarray(pitch[o:o + n]) for o, n in old_off]).astype(np.float16)
        idx["offset"] = np.array(offsets, dtype=np.int64)
        idx["file"] = [f"audio/{i:06d}.flac" for i in range(len(rows))]
        drop = [c for c in ("ipa", "cut_id", "sha256_matches_official") if c in idx.columns]
        idx.drop(columns=drop).to_parquet(d / "index.parquet")
        np.save(d / "pitch.npy", new_pitch)
        remap[corpus] = {int(r): i for i, r in enumerate(rows)}
        print(f"{corpus}: {len(rows)} files, {idx['duration'].sum() / 3600:.2f} h", flush=True)
    for (task, split), t in tables.items():
        meta, corpus = metas[task], metas[task]["sources"][split]
        m = remap[corpus]
        t = dict(t)
        t["utt"] = np.array([m[int(u)] for u in t["utt"]], dtype=t["utt"].dtype)
        d = out / "tasks" / task
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{split}.npz", **t)
        (d / "meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "counts"}, indent=1))
        idx = pd.read_parquet(out / "corpora" / corpus / "index.parquet", columns=["file", "utt_id"])
        classes = meta["classes"]
        with open(d / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            if "phones" in t:                                  # CTC: the utterance's phone sequence
                w.writerow(["file", "utt_id", "phones"])
                off = t["phone_offsets"]
                for i, u in enumerate(t["utt"]):
                    w.writerow([idx.loc[u, "file"], idx.loc[u, "utt_id"],
                                " ".join(classes[p] for p in t["phones"][off[i]:off[i + 1]])])
            else:                                              # a labelled span (whole item, window or phone segment)
                w.writerow(["file", "utt_id", "start_s", "end_s", "label"])
                for u, s, e, y in zip(t["utt"], t["start"], t["end"], t["label"]):
                    w.writerow([idx.loc[u, "file"], idx.loc[u, "utt_id"], f"{s / 100:.2f}", f"{e / 100:.2f}",
                                classes[int(y)]])
        print(f"{task}/{split}: {len(t['utt'])} items", flush=True)
    (out / "norm").mkdir(parents=True, exist_ok=True)
    shutil.copy(FEAT / "librispeech/train-clean-100/stats.json", out / "norm" / "stats.json")
    layout = __doc__.split("OUT_DIR/", 1)[1].split("inference/evaluate.py rebuilds", 1)[0].rstrip()
    (out / "README.md").write_text(
        "# SAL_Project test sets\n\nThe test split of every task in the report \"Parameter Redundancy in Phonetic "
        "Representation\", in the layout the code reads (https://github.com/HimalayanSaswataBose/SAL_Project, "
        "inference/evaluate.py).\n\n```\n" + layout + "\n```\n\nSplits: " +
        ", ".join(f"{t}/{s}" for t, s in SPLITS) + "\n\nSources and licences:\n" +
        "\n".join(f"- {v}" for v in SOURCES.values()) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
