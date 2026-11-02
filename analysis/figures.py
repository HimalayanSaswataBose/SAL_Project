"""Example figures for the attribution analysis (analysis/attribution.py outputs).

    python -m analysis.figures examples phoneme --frontend fbank --classes S,T,IY --per-class 1

One figure per example item, two columns on one shared time axis:

    left column:  Integrated Gradients            right column: Grad-CAM
    waveform (nothing drawn on it)                 waveform
    spectrogram, 4 ms window, 0-8 kHz              spectrogram, 4 ms window
    head only | LoRA r8 | r64 | r256 | full rank   the same five models, same rows

Integrated Gradients (signed, red-white-blue): each cell is one 10 ms frame x one mel bin of the model's
input; red raised the predicted class's score (relative to the mean-speech baseline), blue lowered it.
Each row is scaled to its own 99.5th percentile of |IG|; tasks with pitch input also give the share of
|IG| on the two pitch channels. Grad-CAM (non-negative, black to bright): the front end's last time x
frequency feature maps (40 ms x 19 rows for fbank, x 9 patches for patch) weighted by their mean
gradient for the predicted class, positive part only, mapped back to input frames and mel bins; coarser
than IG and blind to the pitch channels. Each row is scaled to its own maximum.

Phoneme items are drawn for the whole utterance (*_full.png) and for the target phone +-0.4 s
(*_zoom.png); the target phone and its time span are in the title. Attribution cells sit at their
frame's centre (frame k covers samples [160k, 160k + 400)) and their mel bin's centre frequency.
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
from common.data import ROOT as DATA_ROOT

ROOT = Path(__file__).resolve().parents[1]
SR, HOP, WIN = 16000, 160, 400
MODELS = ["head", "lora_r8", "lora_r64", "lora_r256", "full"]
LABEL = {"head": "head only", "lora_r8": "LoRA r8", "lora_r64": "LoRA r64", "lora_r256": "LoRA r256",
         "full": "full rank"}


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


BASELINE_TEXT = {None: "from the training-mean input", "zero": "from the training-mean input",
                 "silence": "from the item's own silence", "blur": "from a blurred copy of the input"}


def examples(task, frontend, att_dir, out, models, limit, only=None, per_class=None, zoom=0.4, ig_baseline=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = Path(att_dir) / task / encoder_dir("d1024_L4", frontend)
    data, get = {}, {}
    for m in models:  # <model>_examples.npz (chosen items, e.g. all models correct) if present, else <model>.npz
        f = d / f"{m}_examples.npz"
        if f.exists():
            data[m] = np.load(f)
            pos = {int(i): k for k, i in enumerate(data[m]["example_index"])}
            get[m] = (lambda z, pos: lambda key, i: z[key][pos[int(i)]])(data[m], pos)
        elif (d / f"{m}.npz").exists():
            data[m] = np.load(d / f"{m}.npz")
            get[m] = (lambda z: lambda key, i: z[key][int(i)])(data[m])
    info = {m: json.loads((d / f"{m}.json").read_text()) for m in data}
    igmaps = {m: np.load(d / f"{m}_ig_{ig_baseline}.npz") for m in data} if ig_baseline else {}
    ref = list(data)[-1]
    z0 = data[ref]
    classes, source = info[ref]["classes"], info[ref]["source"]
    hz = np.array(mel_centres_hz())
    pitch = TASKS[task][1]
    out = Path(out) / "examples" / task / frontend
    out.mkdir(parents=True, exist_ok=True)
    chosen, seen = [], {}
    for i in z0["example_index"]:
        c = classes[int(get[ref]("labels", i))]
        if (only is None or c in only) and (per_class is None or seen.get(c, 0) < per_class):
            chosen.append(i)
            seen[c] = seen.get(c, 0) + 1
    chosen = chosen[:limit]
    for n_done, i in enumerate(chosen):
        utt, start = int(get[ref]("item_utt", i)), int(get[ref]("item_start", i))
        n = len(z0[f"ex{i}_feats"])
        x, row = raw_audio(source, utt)
        x = x[start * HOP: (start + n - 1) * HOP + WIN]
        t_audio = np.arange(len(x)) / SR
        t_frame = (np.arange(n) * HOP + WIN / 2) / SR
        f, t, spec = spectrogram(x, 4, 1, 512)
        y = int(get[ref]("labels", i))
        segs = get[ref]("segs", i)
        preds = {m: classes[int(get[m]("preds", i))] for m in data}
        target = ""
        if segs[0] >= 0:
            s0, e0 = segs[0] * HOP / SR, segs[1] * HOP / SR
            target = f"; target phone {classes[y]} at {s0:.2f}-{e0:.2f} s"
        rows = 2 + len(data)
        fig = plt.figure(figsize=(21, 1.4 * rows + 1.6), constrained_layout=True)
        gs = fig.add_gridspec(rows, 2, height_ratios=[0.9, 1.6] + [1.15] * len(data))
        axes = np.empty((rows, 2), dtype=object)
        for c in range(2):
            for r in range(rows):
                axes[r, c] = fig.add_subplot(gs[r, c], sharex=None if (r == 0 and c == 0) else axes[0, 0])
        verdict = (f"predicted label: {classes[y]} by all {len(preds)} models" if all(v == classes[y] for v in preds.values())
                   else "predicted labels: " + ", ".join(f"{LABEL[m]} {v}" for m, v in preds.items()))
        fig.suptitle(f"{task} ({frontend}), {row.utt_id}{target}\ncorrect label: {classes[y]}   |   {verdict}",
                     fontsize=10)
        axes[0, 0].set_title(f"Integrated Gradients {BASELINE_TEXT[ig_baseline]} for the predicted class "
                             "(red: raises its score, blue: lowers it)", fontsize=9)
        axes[0, 1].set_title("Grad-CAM for the predicted class (front end's last time-frequency layer; non-negative)",
                             fontsize=9)
        for c in range(2):
            ax = axes[0, c]
            ax.plot(t_audio, x, color="#333", lw=0.4)
            ax.set_yticks([])
            ax.set_ylabel("waveform" if c == 0 else "", fontsize=8)
            ax = axes[1, c]
            ax.pcolormesh(t, f, spec, cmap="Greys", shading="auto", vmin=spec.max() - 70, vmax=spec.max())
            ax.set_ylim(0, 8000)
            ax.set_ylabel("spectrogram\n4 ms window\nHz" if c == 0 else "Hz", fontsize=8)
        for r, m in enumerate(data, start=2):
            pred = preds[m]
            label = f"{LABEL[m]}\npredicted: {pred}" + (" (correct)" if pred == classes[y] else " (WRONG)")
            ig = (igmaps[m] if ig_baseline else data[m])[f"ex{i}_ig"].astype(np.float32)
            lim = np.quantile(np.abs(ig[:, :80]), 0.995) or 1.0
            ax = axes[r, 0]
            im_ig = ax.pcolormesh(t_frame, hz, np.clip(ig[:, :80] / lim, -1, 1).T, cmap="RdBu_r", vmin=-1, vmax=1,
                                  shading="nearest")
            if pitch:
                label += f"\npitch {np.abs(ig[:, 80:]).sum() / (np.abs(ig).sum() or 1):.0%} of |IG|"
            ax.set_ylim(0, 8000)
            ax.set_ylabel(label + "\nHz", fontsize=7)
            cam = data[m][f"ex{i}_cam"].astype(np.float32)
            top = cam.max()
            ax = axes[r, 1]
            im_cam = ax.pcolormesh(t_frame, hz, (cam / top if top > 0 else cam).T, cmap="magma", vmin=0, vmax=1,
                                   shading="nearest")
            ax.set_facecolor("black")  # above the top mel-bin centre: the same as zero
            if top <= 0:
                ax.text(0.5, 0.5, "zero everywhere: no positive evidence from the log-mel front end",
                        transform=ax.transAxes, ha="center", va="center", color="white", fontsize=8)
            ax.set_ylim(0, 8000)
            ax.set_ylabel(f"{LABEL[m]}\npredicted: {pred}\nHz", fontsize=7)
        for r in range(rows - 1):
            for c in range(2):
                axes[r, c].tick_params(labelbottom=False)
        for c in range(2):
            axes[-1, c].set_xlabel("time (s)")
        fig.colorbar(im_ig, ax=list(axes[2:, 0]), location="bottom", fraction=0.02, pad=0.01, aspect=60,
                     label="Integrated Gradients / row's 99.5th percentile of |IG|")
        fig.colorbar(im_cam, ax=list(axes[2:, 1]), location="bottom", fraction=0.02, pad=0.01, aspect=60,
                     label="Grad-CAM / row maximum")
        name = f"{task}_{frontend}_item{i:04d}_{classes[y]}"
        fig.savefig(out / f"{name}{'_full' if segs[0] >= 0 else ''}.png", dpi=100)
        if segs[0] >= 0 and zoom:
            axes[0, 0].set_xlim(max(0, s0 - zoom), min(t_audio[-1], e0 + zoom))
            fig.savefig(out / f"{name}_zoom.png", dpi=100)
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
    p.add_argument("--ig-baseline", default=None, choices=["zero", "silence", "blur"],
                   help="draw IG from <model>_ig_<baseline>.npz (analysis.attribution --ig-baseline)")
    args = p.parse_args()
    examples(args.task, args.frontend, args.att, args.out, args.models.split(","), args.limit,
             set(args.classes.split(",")) if args.classes else None, args.per_class, ig_baseline=args.ig_baseline)


if __name__ == "__main__":
    main()
