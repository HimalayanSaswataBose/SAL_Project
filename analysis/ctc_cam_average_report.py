"""Charts of analysis/ctc_cam_average.py: average Grad-CAM (and HiResCAM, grad x input) per phoneme over the test
sample, from full rank down to head only, next to the average spectrogram of the sound.

    python -m analysis.ctc_cam_average_report OUT/cam_avg --figures DIR [--md FILE]

Writes, per map:
  overview_<map>_<encoder>.png   rows: the 39 phonemes; x: frequency. Top: the average share of the map per mel bin
                                 inside the phone (each phoneme scaled to its maximum), next to the phone's average
                                 normalised log-mel. Bottom: the same relative to the model's average over all
                                 phonemes (log2), next to the phone's log-mel minus the all-phoneme average: where a
                                 phoneme's evidence (or energy) is above the usual.
  <map>/<phoneme>.png            rows: models; columns: the average log-mel of the phoneme (+-150 ms around the
                                 segment's centre), then the average map from full rank to head only; dashed: the
                                 phoneme's median segment; the number: the share of the utterance's map inside the
                                 segment (+-20 ms).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ENCS = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "vit_base_s2": "ViT-20ms",
        "hubert_base_mel": "MelHuBERT", "tera_large_s2": "TERA-20ms"}
MODES = ["full", "lora_r256", "lora_r128", "lora_r64", "lora_r32", "lora_r16", "lora_r8", "head"]  # the user's order
MAP_NAME = {"cam": "Grad-CAM", "hires": "HiResCAM", "gxi": "grad x input"}
ORDER = ["IY", "IH", "EY", "EH", "AE", "AH", "AA", "AO", "OW", "UH", "UW", "ER", "AW", "AY", "OY",
         "W", "Y", "R", "L", "M", "N", "NG", "P", "B", "T", "D", "K", "G", "CH", "JH",
         "F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"]
BLUES = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#a32b2a"]
W = 15


def mel_centres_hz(n=80, low=20.0, high=8000.0):
    mel = lambda f: 1127.0 * math.log(1 + f / 700.0)
    lo, hi = mel(low), mel(high)
    d = (hi - lo) / (n + 1)
    return np.array([700.0 * (math.exp((lo + (b + 1) * d) / 1127.0) - 1) for b in range(n)])


HZ = mel_centres_hz()
TICKS = [(int(np.argmin(np.abs(HZ - f))), lab) for f, lab in
         [(250, "0.25"), (500, "0.5"), (1000, "1"), (2000, "2"), (4000, "4"), (7600, "8")]]


def mode_label(m):
    return {"head": "head only", "full": "full rank"}.get(m, m.replace("lora_r", "LoRA r"))


def cmaps():
    from matplotlib.colors import LinearSegmentedColormap
    return (LinearSegmentedColormap.from_list("blues", BLUES), LinearSegmentedColormap.from_list("div", DIVERGING))


def load(root):
    runs = {}
    for enc in ENCS:
        for mode in MODES:
            f = sorted((Path(root) / enc).glob(f"{mode}_s*.npz"))
            if f:
                runs[(enc, mode)] = np.load(f[0])
    return runs


def freq_axis(ax, rows=False):
    ax.set_xticks([t for t, _ in TICKS], [l for _, l in TICKS], fontsize=6)
    if not rows:
        ax.set_yticks([])


def overview(runs, m, enc, classes, path):
    """Phonemes x frequency: the map's profile inside the phone per capacity, next to the spectrum."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blues, div = cmaps()
    modes = [mo for mo in MODES if (enc, mo) in runs and f"{m}_prof" in runs[(enc, mo)].files]
    if not modes:
        return False
    idx = [classes.index(p) for p in ORDER if p in classes]
    z0 = runs[(enc, modes[0])]
    spec = z0["spec_in"][idx] / np.maximum(z0["n_item"][idx, None], 1)
    fig, axes = plt.subplots(2, len(modes) + 1, figsize=(1.55 * (len(modes) + 1) + 0.6, 9.2), squeeze=False)
    # column 0: the sound
    s_top = spec - spec.min(1, keepdims=True)
    s_top /= np.maximum(s_top.max(1, keepdims=True), 1e-9)
    axes[0][0].imshow(s_top, aspect="auto", cmap=blues, vmin=0, vmax=1, interpolation="nearest")
    dev = spec - spec.mean(0)
    lim = np.abs(dev).max()
    axes[1][0].imshow(dev, aspect="auto", cmap=div, vmin=-lim, vmax=lim, interpolation="nearest")
    axes[0][0].set_title("log-mel\n(normalised input)", fontsize=7)
    axes[1][0].set_title("log-mel minus\nall-phoneme mean", fontsize=7)
    for c, mo in enumerate(modes, start=1):
        z = runs[(enc, mo)]
        n = np.maximum(z[f"{m}_n"][idx, None], 1)
        prof = z[f"{m}_prof"][idx] / n
        top = prof / np.maximum(prof.max(1, keepdims=True), 1e-12)
        axes[0][c].imshow(top, aspect="auto", cmap=blues, vmin=0, vmax=1, interpolation="nearest")
        ratio = np.log2(np.maximum(prof, 1e-9) / np.maximum(prof.mean(0, keepdims=True), 1e-9))
        axes[1][c].imshow(np.clip(ratio, -2, 2), aspect="auto", cmap=div, vmin=-2, vmax=2, interpolation="nearest")
        empty = z[f"{m}_empty"].sum() / max(z["n_item"].sum(), 1)
        axes[0][c].set_title(mode_label(mo) + (f"\n{empty:.0%} empty maps" if empty >= 0.01 else "\n"), fontsize=7)
        axes[1][c].set_title(mode_label(mo) + "\nvs its phoneme mean", fontsize=7)
    for r in range(2):
        for c in range(len(modes) + 1):
            ax = axes[r][c]
            freq_axis(ax)
            if c == 0:
                ax.set_yticks(range(len(idx)), [classes[i] for i in idx], fontsize=5.5)
            if r == 1:
                ax.set_xlabel("kHz", fontsize=6)
    fig.suptitle(f"{ENCS[enc]}: average {MAP_NAME[m]} inside the phone, per phoneme (top: each phoneme scaled to its "
                 f"maximum; bottom: log2 ratio to the model's average over phonemes, clipped at +-2)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def per_phoneme(runs, m, classes, out_dir):
    """One figure per phoneme: rows = models, columns = the spectrogram then full rank ... head only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blues, _ = cmaps()
    encs = [e for e in ENCS if any((e, mo) in runs and f"{m}_acc" in runs[(e, mo)].files for mo in MODES)]
    if not encs:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in ORDER:
        y = classes.index(p)
        fig, axes = plt.subplots(len(encs), len(MODES) + 1, figsize=(1.45 * (len(MODES) + 1), 1.55 * len(encs) + 0.6),
                                 squeeze=False)
        for r, e in enumerate(encs):
            have = [mo for mo in MODES if (e, mo) in runs]
            z0 = runs[(e, have[0])]
            spec = z0["spec"][y] / np.maximum(z0["spec_n"][y][:, None], 1)
            half = z0["dur"][y] / max(z0["n_item"][y], 1) / 2
            ax = axes[r][0]
            ax.imshow(spec.T, origin="lower", aspect="auto", cmap="Greys", interpolation="nearest")
            ax.set_ylabel(ENCS[e], fontsize=7)
            if r == 0:
                ax.set_title(f"log-mel (n={int(z0['n_item'][y])})", fontsize=7)
            for c, mo in enumerate(MODES, start=1):
                ax = axes[r][c]
                z = runs.get((e, mo))
                if z is None or f"{m}_acc" not in z.files or z[f"{m}_n"][y] == 0:
                    ax.set_axis_off()
                    continue
                avg = z[f"{m}_acc"][y] / z[f"{m}_n"][y]
                ax.imshow(avg.T, origin="lower", aspect="auto", cmap=blues, vmin=0, vmax=max(avg.max(), 1e-12),
                          interpolation="nearest")
                share = z[f"{m}_inside"][y] / z[f"{m}_n"][y]
                ax.text(0.03, 0.97, f"{share:.0%}", transform=ax.transAxes, fontsize=6, va="top", ha="left",
                        color="#0b0b0b", bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1))
                if r == 0:
                    ax.set_title(mode_label(mo), fontsize=7)
            for c in range(len(MODES) + 1):
                ax = axes[r][c]
                if not ax.axison:
                    continue
                for xline in (W - half, W + half):
                    ax.axvline(xline, color="#eb6834", ls="--", lw=0.7)
                ax.set_xticks([0, W, 2 * W], ["-150", "0", "+150"] if r == len(encs) - 1 else [], fontsize=5)
                ax.set_yticks([t for t, _ in TICKS] if c == 0 else [], [l for _, l in TICKS] if c == 0 else [], fontsize=5)
        fig.suptitle(f"/{p.lower()}/: average {MAP_NAME[m]} over the test sample, full rank to head only "
                     f"(ms from the segment's centre; kHz; dashed: median segment; %: share of the utterance's map "
                     f"inside the segment +-20 ms)", fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        path = out_dir / f"{p}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--figures", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    runs = load(a.root)
    z = next(iter(runs.values()))
    classes = [str(c) for c in z["classes"]]
    fig_dir = Path(a.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    md = ["# Average Grad-CAM per phoneme, full rank to head only", "",
          f"Test sample: up to 300 segments per phoneme ({int(z['n_item'].sum())} segments; every segment of /zh/ "
          "and /oy/), test-clean utterances of at most 10 s, the same segments for every model. Seed-0 checkpoints "
          "(ViT-20ms LoRA r8-r64: seed 1). Grad-CAM and HiResCAM exist only where the front end keeps a frequency "
          "axis (the Conformers, ViT-20ms); MelHuBERT and TERA map each 10 ms frame's 80 bins linearly, so their "
          "frequency-resolved map is grad x input.", ""]
    for m in ("cam", "hires", "gxi"):
        md += [f"## {MAP_NAME[m]}", ""]
        for enc in ENCS:
            path = fig_dir / f"overview_{m}_{enc}.png"
            if overview(runs, m, enc, classes, path):
                md += [f"![{MAP_NAME[m]} {ENCS[enc]}]({path})", ""]
        paths = per_phoneme(runs, m, classes, fig_dir / m)
        if paths:
            md += ["Per phoneme: " + ", ".join(f"[/{p.stem.lower()}/]({p})" for p in paths), ""]
    text = "\n".join(md) + "\n"
    if a.md:
        Path(a.md).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
