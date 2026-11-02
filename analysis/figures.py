"""Figures for the attribution analysis (analysis/attribution.py outputs).

    python -m analysis.figures examples phoneme --frontend fbank   # waveform + spectrograms + maps
    python -m analysis.figures summary                              # profiles over all items

Example figures put the raw audio of an item next to what each model used from it. All panels
share one time axis:
  1. waveform, with each model's Integrated-Gradients importance over time (|IG| summed over
     channels, per 10 ms frame); phoneme items also show the MFA phone labels and the target segment;
  2. wideband spectrogram (4 ms Hamming window: formants, bursts, glottal pulses), with contours
     around the input cells holding the top 5% and 15% of the full-rank model's positive IG;
  3. narrowband spectrogram (40 ms window: harmonics, so pitch), with the same contours; F0 (Praat)
     is drawn on tasks that use pitch;
  4. one row per model: signed IG over the 80 log-mel bins (red supports the predicted class, blue
     opposes it), then the full-rank model's Grad-CAM.
IG lives on the log-mel grid: frame k covers samples [160k, 160k + 400) and bin b is drawn at its
mel centre frequency.
"""
import argparse
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from analysis.attribution import TASKS, mel_centres_hz
from common.cli import encoder_dir
from common.data import ROOT as DATA_ROOT, FeatureStore, load_table, task_meta

ROOT = Path(__file__).resolve().parents[1]
SR, HOP, WIN = 16000, 160, 400
MODELS = ["head", "lora_r8", "lora_r64", "lora_r256", "full"]
LABEL = {"head": "head only", "lora_r8": "LoRA r8", "lora_r64": "LoRA r64", "lora_r256": "LoRA r256",
         "full": "full rank"}
COLOURS = {"head": "#9a9a9a", "lora_r8": "#7fb3e6", "lora_r64": "#3b7dd8", "lora_r256": "#1b3f8f",
           "full": "#d0342c"}


def raw_audio(source, utt):
    """int16 samples of utterance `utt` (row of the source's index.parquet) from the raw archive."""
    import pyarrow.parquet as pq
    import soundfile as sf
    corpus, split = source.split("/")
    raw = DATA_ROOT / "data" / "raw"
    idx = pq.read_table(DATA_ROOT / "data" / "features" / source / "index.parquet").to_pandas()
    if corpus == "librispeech":
        with tarfile.open(raw / "librispeech_ipapack" / split / "recording.000000.tar", "r:") as tf:
            data = tf.extractfile(tf.getmember(f"{idx.cut_id[utt]}.flac")).read()
    else:
        with zipfile.ZipFile(raw / "cremad" / "crema-d.zip") as z:
            name = next(n for n in z.namelist() if n.endswith(f"/{idx.utt_id[utt]}.wav"))
            data = z.read(name)
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    assert sr == SR
    return x, idx.iloc[utt]


def spectrogram(x, win_ms, hop_ms, nfft):
    from scipy.signal import stft
    nper = int(SR * win_ms / 1000)
    f, t, z = stft(x, SR, window="hamming", nperseg=nper, noverlap=nper - int(SR * hop_ms / 1000), nfft=nfft,
                   boundary=None, padded=False)
    return f, t + nper / 2 / SR - nper / 2 / SR, 20 * np.log10(np.abs(z) + 1e-6)


def phone_labels(task, utt, frame0, n):
    """(start s, end s, phone) of the MFA segments inside frames [frame0, frame0 + n) (phoneme only)."""
    t = load_table(task, "test")
    classes = task_meta(task)["classes"]
    rows = np.flatnonzero(t["utt"] == utt)
    return [((t["start"][r] - frame0) * HOP / SR, (t["end"][r] - frame0) * HOP / SR, classes[t["label"][r]])
            for r in rows if frame0 <= t["start"][r] < frame0 + n]


def examples(task, frontend, att_dir, out, models, limit, only=None, per_class=None, zoom=0.4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    d = Path(att_dir) / task / encoder_dir("d1024_L4", frontend)
    data = {m: np.load(d / f"{m}.npz") for m in models if (d / f"{m}.npz").exists()}
    info = {m: json.loads((d / f"{m}.json").read_text()) for m in data}
    ref = "full" if "full" in data else list(data)[-1]
    z0 = data[ref]
    classes, source = info[ref]["classes"], info[ref]["source"]
    hz = np.array(mel_centres_hz())
    pitch = TASKS[task][1]
    store = FeatureStore(source) if pitch else None
    out = Path(out) / "examples" / task / frontend
    out.mkdir(parents=True, exist_ok=True)
    chosen, seen = [], {}
    for i in z0["example_index"]:
        c = classes[int(z0["labels"][i])]
        if (only is None or c in only) and (per_class is None or seen.get(c, 0) < per_class):
            chosen.append(i)
            seen[c] = seen.get(c, 0) + 1
    chosen = chosen[:limit]
    for n_done, i in enumerate(chosen):
        utt, start = int(z0["item_utt"][i]), int(z0["item_start"][i])
        feats = z0[f"ex{i}_feats"].astype(np.float32)
        n = len(feats)
        x, row = raw_audio(source, utt)
        x = x[start * HOP: (start + n - 1) * HOP + WIN]
        t_audio = np.arange(len(x)) / SR
        t_frame = (np.arange(n) * HOP + WIN / 2) / SR
        rows = 3 + len(data) + 1
        fig, axes = plt.subplots(rows, 1, figsize=(13, 2.0 * rows), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1.6, 1.6] + [1] * (len(data) + 1)})
        y, pred = int(z0["labels"][i]), {m: int(data[m]["preds"][i]) for m in data}
        title = (f"{task} ({frontend}) item {i}: {row.utt_id}, true {classes[y]}; predicted "
                 + ", ".join(f"{LABEL[m]} {classes[pred[m]]}" for m in data))
        fig.suptitle(title, fontsize=9, y=0.998)
        # 1. waveform + IG over time
        ax = axes[0]
        ax.plot(t_audio, x / (np.abs(x).max() or 1), color="#555", lw=0.4)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("waveform")
        ax2 = ax.twinx()
        for m in data:
            ig = data[m][f"ex{i}_ig"].astype(np.float32)
            prof = np.abs(ig).sum(1)
            ax2.plot(t_frame, prof / (prof.max() or 1), color=COLOURS[m], lw=1.1, label=LABEL[m])
        if pitch:  # the reference model's attribution on the two pitch channels, same scale as its total
            ig = data[ref][f"ex{i}_ig"].astype(np.float32)
            tot = np.abs(ig).sum(1)
            ax2.plot(t_frame, np.abs(ig[:, 80:]).sum(1) / (tot.max() or 1), color="#1b9e77", lw=1.1, ls="--",
                     label=f"{LABEL[ref]}: pitch channels")
        ax2.set_ylim(0, 1.6)
        ax2.set_yticks([])
        ax2.legend(loc="upper right", fontsize=7, ncol=len(data))
        segs = z0["segs"][i]
        if segs[0] >= 0:
            s0, e0 = segs[0] * HOP / SR, segs[1] * HOP / SR
            for a in axes[:3]:
                a.axvspan(s0, e0, color="#f2c14e", alpha=0.25, lw=0)
            for a_, b_, ph in phone_labels(task, utt, start, n):
                ax.text((a_ + b_) / 2, 1.0, ph, ha="center", va="bottom", fontsize=6, color="#333")
                ax.axvline(a_, color="#bbb", lw=0.3)
        # 2-3. spectrograms + contours of the reference model's positive IG
        pos = np.clip(data[ref][f"ex{i}_ig"].astype(np.float32)[:, :80], 0, None)
        pos = gaussian_filter(pos, (1.0, 1.0))
        levels = [np.quantile(pos, 0.85), np.quantile(pos, 0.95)]
        for ax, (name, win, hop, nfft) in zip(axes[1:3], [("wideband (4 ms)", 4, 1, 512),
                                                         ("narrowband (40 ms)", 40, 5, 2048)]):
            f, t, s = spectrogram(x, win, hop, nfft)
            ax.pcolormesh(t, f, s, cmap="Greys", shading="auto", vmin=s.max() - 70, vmax=s.max())
            if levels[1] > levels[0] > 0:
                ax.contour(t_frame, hz, pos.T, levels=levels, colors=["#e9a23b", "#d0342c"], linewidths=[0.7, 1.1])
            top = 2000 if (pitch and win == 40) else 8000  # pitch tasks: narrowband shows the harmonics
            ax.set_ylim(0, top)
            ax.set_ylabel(f"{name}\nHz")
        if pitch:
            f0 = store.span(utt, start, start + n)[1][:, 0].astype(float)
            f0[f0 <= 0] = np.nan
            axes[2].plot(t_frame, f0, color="#1b9e77", lw=2.0, label="F0 (Praat)")
            axes[2].legend(loc="upper left", fontsize=7)
        axes[1].set_title(f"contours: top 15% / 5% of {LABEL[ref]} positive IG", fontsize=8, loc="right")
        # 4. signed IG per model on the log-mel grid
        for ax, m in zip(axes[3:3 + len(data)], data):
            ig = data[m][f"ex{i}_ig"].astype(np.float32)
            lim = np.quantile(np.abs(ig[:, :80]), 0.995) or 1
            ax.pcolormesh(t_frame, hz, ig[:, :80].T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
            ax.set_yscale("symlog", linthresh=1000)
            ax.set_ylim(20, 8000)
            ax.set_ylabel(f"{LABEL[m]}\nIG, Hz", fontsize=8)
            if pitch:
                share = np.abs(ig[:, 80:]).sum() / (np.abs(ig).sum() or 1)
                ax.text(0.995, 0.92, f"pitch share {share:.0%}", transform=ax.transAxes, ha="right", fontsize=7)
        ax = axes[-1]
        cam = data[ref][f"ex{i}_cam"].astype(np.float32)
        ax.pcolormesh(t_frame, hz, cam.T, cmap="magma", shading="auto")
        ax.set_yscale("symlog", linthresh=1000)
        ax.set_ylim(20, 8000)
        ax.set_ylabel(f"Grad-CAM\n{LABEL[ref]}", fontsize=8)
        if cam.max() <= 0:
            ax.text(0.5, 0.5, "no positive Grad-CAM evidence from the mel front end", transform=ax.transAxes,
                    ha="center", va="center", color="white", fontsize=8)
        ax.set_xlabel("time (s)")
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        name = f"{task}_{frontend}_item{i:04d}_{classes[y]}"
        fig.savefig(out / f"{name}.png", dpi=110)
        if segs[0] >= 0 and zoom:  # the same figure around the target phone
            axes[0].set_xlim(max(0, s0 - zoom), min(t_audio[-1], e0 + zoom))
            fig.savefig(out / f"{name}_zoom.png", dpi=110)
        plt.close(fig)
        print(f"wrote {task} {frontend} item {i} ({n_done + 1})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["examples"])
    p.add_argument("task", choices=list(TASKS))
    p.add_argument("--frontend", default="fbank")
    p.add_argument("--att", default=str(ROOT / "runs" / "attribution"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2" / "figures"))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--classes", default=None, help="only examples of these true classes, e.g. S,SH,T,IY")
    p.add_argument("--per-class", type=int, default=None, help="at most this many examples per class")
    args = p.parse_args()
    examples(args.task, args.frontend, args.att, args.out, args.models.split(","), args.limit,
             set(args.classes.split(",")) if args.classes else None, args.per_class)


if __name__ == "__main__":
    main()
