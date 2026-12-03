"""Exemplary test samples of the four Study B tasks for the slides (template slide 4: "show the exemplary samples
from the DB"): 80-bin log-mel of one test item per task, with its label. Writes slides/fig_db_samples.png.

    python slides/db_samples.py        # CPU; reads data/features and data/tasks
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEAT = Path.home() / "SAL_Project/data/features"
TASKS = ROOT / "data" / "tasks"


def load(corpus, utt, start, end):
    idx = pd.read_parquet(FEAT / corpus / "index.parquet", columns=["utt_id", "offset", "n_frames"])
    fb = np.load(FEAT / corpus / "fbank.npy", mmap_mode="r")
    o = int(idx.loc[utt, "offset"])
    return np.asarray(fb[o + start:o + end], np.float32), idx.loc[utt, "utt_id"]


def table(task, split="test"):
    meta = json.loads((TASKS / task / "meta.json").read_text())
    with np.load(Path("/share6/saswata.bose/SAL_Project/data/tasks") / task / f"{split}.npz") as z:
        return meta, {k: z[k] for k in z.files}


def main():
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6), gridspec_kw={"width_ratios": [1.5, 1.28, 1.2, 1.0]})
    # phoneme: 1.5 s of a test-clean utterance with its MFA phone segments (Study A table: start/end/label)
    meta, t = table("phoneme")
    u = int(t["utt"][0])
    rows = np.flatnonzero(t["utt"] == u)
    s0 = int(t["start"][rows[0]])
    x, uid = load("librispeech/test-clean", u, s0, s0 + 150)
    ax = axes[0]
    ax.imshow(x.T, origin="lower", aspect="auto", cmap="Blues")
    for k, r in enumerate(rows):
        s, e = int(t["start"][r]) - s0, int(t["end"][r]) - s0
        if e > 150:
            break
        ax.axvline(s, color="#C47A36", lw=0.6)
        ax.text((s + e) / 2, 81 + 6 * (k % 2), meta["classes"][int(t["label"][r])], ha="center", va="bottom",
                fontsize=6.5, clip_on=False)
    ax.set_title(f"Phoneme: LibriSpeech test-clean\n{uid}", fontsize=8, pad=18)
    # speaker: one 1.28 s CPC test window
    meta, t = table("speaker_cpc")
    x, uid = load("librispeech/train-clean-100", int(t["utt"][0]), int(t["start"][0]), int(t["end"][0]))
    axes[1].imshow(x.T, origin="lower", aspect="auto", cmap="Blues")
    axes[1].set_title(f"Speaker ID: 1.28 s window\nspeaker {meta['classes'][int(t['label'][0])]}", fontsize=8, pad=12)
    # emotion: a CREMA-D test clip
    meta, t = table("emotion_random")
    i = int(np.flatnonzero(np.array(meta["classes"])[t["label"]] == "ANG")[0])
    x, uid = load("cremad/all", int(t["utt"][i]), int(t["start"][i]), int(t["end"][i]))
    axes[2].imshow(x.T, origin="lower", aspect="auto", cmap="Blues")
    axes[2].set_title(f"Emotion: CREMA-D\n{uid}  (label ANG)", fontsize=8, pad=12)
    # keyword: a Speech Commands test clip
    meta, t = table("kws")
    i = int(np.flatnonzero(np.array(meta["classes"])[t["label"]] == "yes")[0])
    x, uid = load("speech_commands/v0.02", int(t["utt"][i]), int(t["start"][i]), int(t["end"][i]))
    axes[3].imshow(x.T, origin="lower", aspect="auto", cmap="Blues")
    axes[3].set_title(f"Keyword: Speech Commands v2\n{uid.split('/')[-1]}  (label yes)", fontsize=8, pad=12)
    for ax in axes:
        ax.set_xlabel("10 ms frames", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("mel bin", fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("fig_db_samples.png"), dpi=250)


if __name__ == "__main__":
    main()
