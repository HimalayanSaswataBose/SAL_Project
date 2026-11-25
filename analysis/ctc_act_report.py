"""Report of the activation-only control (analysis/ctc_act_average.py) next to the HiResCAM averages of
analysis/ctc_cam_average.py, for the models whose front end keeps a frequency axis (the Conformers, ViT-20ms).

The question: is the frequency alignment of HiResCAM at low capacity (head only, LoRA) evidence the model learned
to use, or the spectrum passed through the frozen front end? If the activation alone already shows a phoneme's
pattern as strongly as HiResCAM, the gradient adds nothing there.

    python -m analysis.ctc_act_report CAM_AVG ACT_AVG --figures DIR [--md FILE]

Writes
  control_<encoder>.png   phonemes x frequency, inside the phone: log-mel | activation only (the frozen front end of
                          head only and LoRA) | |A| | HiResCAM head, LoRA r8, r256, full | activation only of the
                          full-rank front end. Top: each phoneme scaled to its maximum; bottom: log2 ratio to the
                          map's own average over phonemes (where the phoneme stands out).
  control/<phoneme>.png   rows: models; columns: log-mel, then the same maps over time x frequency (+-150 ms)
and, per phone group, the share of the map in the band where acoustic phonetics puts the group's cue over the share
for all phones (band enrichment; 1 = no preference), with the share of the map inside the segment (+-20 ms).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.ctc_cam_average_report import HZ, ORDER, TICKS, W, cmaps, freq_axis

ENCS = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "vit_base_s2": "ViT-20ms"}
MODES = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
GROUPS = [("/s z/", {"S", "Z"}, (4000, 8001)), ("/sh zh ch jh/", {"SH", "ZH", "CH", "JH"}, (2000, 4000)),
          ("nasals", {"M", "N", "NG"}, (0, 500)), ("front vowels", {"IY", "IH", "EY", "EH", "AE"}, (1500, 3000)),
          ("back vowels", {"UW", "UH", "OW", "AO", "AA"}, (250, 1200))]
# (label, mode, map): the columns of the comparison
COLS = [("activation only", "head", "act"), ("|A|", "head", "anorm"), ("HiResCAM head", "head", "hires"),
        ("HiResCAM LoRA r8", "lora_r8", "hires"), ("HiResCAM LoRA r256", "lora_r256", "hires"),
        ("HiResCAM full", "full", "hires"), ("activation only,\nfull-rank front end", "full", "act")]
PHONE_COLS = [("activation only", "head", "act"), ("HiResCAM head", "head", "hires"),
              ("HiResCAM LoRA r64", "lora_r64", "hires"), ("HiResCAM full", "full", "hires"),
              ("activation only,\nfull rank", "full", "act")]


def load(cam_root, act_root):
    """{(enc, mode): {key: array}} merging the cam_avg and the activation-only file of each run; and the
    front-end checksums of the activation runs."""
    runs, sums = {}, {}
    for enc in ENCS:
        for mode in MODES:
            d = {}
            for root in (cam_root, act_root):
                f = sorted((Path(root) / enc).glob(f"{mode}_s*.npz"))
                if f:
                    z = np.load(f[0])
                    d.update({k: z[k] for k in z.files if k not in d})
                    js = f[0].with_suffix(".json")
                    if root == act_root and js.exists():
                        sums[(enc, mode)] = json.loads(js.read_text()).get("front_end_checksum", {})
            if d:
                runs[(enc, mode)] = d
    return runs, sums


def profile(z, m, idx):
    return z[f"{m}_prof"][idx] / np.maximum(z[f"{m}_n"][idx, None], 1)


def enrichment(z, m, classes):
    out = {}
    tot_p, tot_n = z[f"{m}_prof"].sum(0), z[f"{m}_n"].sum()
    for name, members, (lo, hi) in GROUPS:
        band = (HZ >= lo) & (HZ < hi)
        g = [classes.index(p) for p in members if p in classes]
        grp = z[f"{m}_prof"][g].sum(0)[band].sum() / max(z[f"{m}_n"][g].sum(), 1)
        out[name] = grp / max(tot_p[band].sum() / max(tot_n, 1), 1e-12)
    return out


def inside(z, m):
    n = z[f"{m}_n"]
    ok = n > 0
    return float(np.mean(z[f"{m}_inside"][ok] / n[ok]))


def overview(runs, enc, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blues, div = cmaps()
    cols = [c for c in COLS if (enc, c[1]) in runs and f"{c[2]}_prof" in runs[(enc, c[1])]]
    if not cols:
        return False
    idx = [classes.index(p) for p in ORDER if p in classes]
    z0 = runs[(enc, cols[0][1])]
    spec = z0["spec_in"][idx] / np.maximum(z0["n_item"][idx, None], 1)
    fig, axes = plt.subplots(2, len(cols) + 1, figsize=(1.6 * (len(cols) + 1) + 0.6, 9.2), squeeze=False)
    s_top = spec - spec.min(1, keepdims=True)
    s_top /= np.maximum(s_top.max(1, keepdims=True), 1e-9)
    axes[0][0].imshow(s_top, aspect="auto", cmap=blues, vmin=0, vmax=1, interpolation="nearest")
    dev = spec - spec.mean(0)
    lim = np.abs(dev).max()
    axes[1][0].imshow(dev, aspect="auto", cmap=div, vmin=-lim, vmax=lim, interpolation="nearest")
    axes[0][0].set_title("log-mel\n(normalised input)", fontsize=7)
    axes[1][0].set_title("log-mel minus\nall-phoneme mean", fontsize=7)
    for c, (label, mo, m) in enumerate(cols, start=1):
        prof = profile(runs[(enc, mo)], m, idx)
        axes[0][c].imshow(prof / np.maximum(prof.max(1, keepdims=True), 1e-12), aspect="auto", cmap=blues,
                          vmin=0, vmax=1, interpolation="nearest")
        ratio = np.log2(np.maximum(prof, 1e-9) / np.maximum(prof.mean(0, keepdims=True), 1e-9))
        axes[1][c].imshow(np.clip(ratio, -2, 2), aspect="auto", cmap=div, vmin=-2, vmax=2, interpolation="nearest")
        axes[0][c].set_title(label, fontsize=7)
        axes[1][c].set_title(label + "\nvs its phoneme mean", fontsize=7)
    for r in range(2):
        for c in range(len(cols) + 1):
            ax = axes[r][c]
            freq_axis(ax)
            if c == 0:
                ax.set_yticks(range(len(idx)), [classes[i] for i in idx], fontsize=5.5)
            if r == 1:
                ax.set_xlabel("kHz", fontsize=6)
    fig.suptitle(f"{ENCS[enc]}: activation-only control vs HiResCAM, average inside the phone per phoneme (top: "
                 f"each phoneme scaled to its maximum; bottom: log2 ratio to the map's average over phonemes, clipped "
                 f"at +-2)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def per_phoneme(runs, classes, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blues, _ = cmaps()
    encs = [e for e in ENCS if (e, "head") in runs and "act_acc" in runs[(e, "head")]]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in ORDER:
        y = classes.index(p)
        fig, axes = plt.subplots(len(encs), len(PHONE_COLS) + 1, figsize=(1.6 * (len(PHONE_COLS) + 1), 1.6 * len(encs) + 0.7),
                                 squeeze=False)
        for r, e in enumerate(encs):
            z0 = runs[(e, "head")]
            spec = z0["spec"][y] / np.maximum(z0["spec_n"][y][:, None], 1)
            half = z0["dur"][y] / max(z0["n_item"][y], 1) / 2
            axes[r][0].imshow(spec.T, origin="lower", aspect="auto", cmap="Greys", interpolation="nearest")
            axes[r][0].set_ylabel(ENCS[e], fontsize=7)
            if r == 0:
                axes[r][0].set_title(f"log-mel (n={int(z0['n_item'][y])})", fontsize=7)
            for c, (label, mo, m) in enumerate(PHONE_COLS, start=1):
                ax = axes[r][c]
                z = runs.get((e, mo))
                if z is None or f"{m}_acc" not in z or z[f"{m}_n"][y] == 0:
                    ax.set_axis_off()
                    continue
                avg = z[f"{m}_acc"][y] / z[f"{m}_n"][y]
                ax.imshow(avg.T, origin="lower", aspect="auto", cmap=blues, vmin=0, vmax=max(avg.max(), 1e-12),
                          interpolation="nearest")
                share = z[f"{m}_inside"][y] / z[f"{m}_n"][y]
                ax.text(0.03, 0.97, f"{share:.0%}", transform=ax.transAxes, fontsize=6, va="top", ha="left",
                        color="#0b0b0b", bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1))
                if r == 0:
                    ax.set_title(label, fontsize=7)
            for c in range(len(PHONE_COLS) + 1):
                ax = axes[r][c]
                if not ax.axison:
                    continue
                for xline in (W - half, W + half):
                    ax.axvline(xline, color="#eb6834", ls="--", lw=0.7)
                ax.set_xticks([0, W, 2 * W], ["-150", "0", "+150"] if r == len(encs) - 1 else [], fontsize=5)
                ax.set_yticks([t for t, _ in TICKS] if c == 0 else [], [l for _, l in TICKS] if c == 0 else [], fontsize=5)
        fig.suptitle(f"/{p.lower()}/: activation only vs HiResCAM (ms from the segment's centre; kHz; dashed: median "
                     f"segment; %: share of the utterance's map inside the segment +-20 ms)", fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        path = out_dir / f"{p}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam_root")
    ap.add_argument("act_root")
    ap.add_argument("--figures", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    runs, sums = load(a.cam_root, a.act_root)
    z = next(iter(runs.values()))
    classes = [str(c) for c in z["classes"]]
    fig_dir = Path(a.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    md = ["# Activation-only control for the average HiResCAM maps", "",
          "HiResCAM = relu(sum over channels of activation x gradient) at the front end's output. For head only and "
          "LoRA, that front end is frozen, so its maps could show the spectrum passed through the front end rather "
          "than evidence the model learned. The control keeps the activation and drops the gradient: **activation "
          "only** = relu(sum over channels of the activation) (HiResCAM with the gradient set to 1); **|A|** = the "
          "activation's magnitude over channels (the patch projections are linear, so the activation is signed). "
          "Same test segments, alignment, normalisation and windows as CAM_AVERAGE.md; seed-0 checkpoints (ViT-20ms "
          "LoRA r8-r64: seed 1).", ""]
    # is the front end really the same for head only and every LoRA rank?
    lines = []
    for enc in ENCS:
        ref = sums.get((enc, "head"))
        same = [mo for mo in MODES if mo != "head" and sums.get((enc, mo)) is not None and ref is not None
                and all(abs(sums[(enc, mo)].get(k, np.nan) - v) <= 1e-4 * max(abs(v), 1) for k, v in ref.items())]
        diff = [mo for mo in MODES if mo != "head" and (enc, mo) in sums and mo not in same]
        lines.append(f"- {ENCS[enc]}: front-end activations equal to head only's for {len(same)} of "
                     f"{len(same) + len(diff)} other runs" + (f"; different: {', '.join(diff)}" if diff else ""))
    md += ["Front end check (sum of the activations of the first utterances):", ""] + lines + [""]
    # band enrichment and time share
    head = ["map"] + [g[0] for g in GROUPS] + ["inside segment"]
    md += ["## Band enrichment per phone group", "",
           "Share of the map, inside the phone, in the band where the group's cue lies (/s z/ 4-8 kHz, /sh zh ch "
           "jh/ 2-4 kHz, nasals below 500 Hz, front vowels 1.5-3 kHz, back vowels 250-1,200 Hz), over the same share "
           "for all phones: 1 = no preference. Last column: share of the utterance's map inside the segment +-20 ms "
           "(mean over phonemes).", ""]
    rows_json = {}
    for enc in ENCS:
        md += [f"**{ENCS[enc]}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        maps = [("activation only (frozen front end)", "head", "act"), ("|A| (frozen front end)", "head", "anorm")] + \
               [(f"HiResCAM {mo.replace('lora_r', 'LoRA r').replace('head', 'head only').replace('full', 'full rank')}",
                 mo, "hires") for mo in MODES] + \
               [("activation only, full-rank front end", "full", "act"), ("|A|, full-rank front end", "full", "anorm")]
        for label, mo, m in maps:
            zz = runs.get((enc, mo))
            if zz is None or f"{m}_prof" not in zz:
                continue
            e = enrichment(zz, m, classes)
            t = inside(zz, m)
            rows_json[f"{enc}|{label}"] = {**e, "inside": t}
            md.append(f"| {label} | " + " | ".join(f"{e[g[0]]:.2f}" for g in GROUPS) + f" | {t:.0%} |")
        md.append("")
    md += ["## Charts", ""]
    for enc in ENCS:
        path = fig_dir / f"control_{enc}.png"
        if overview(runs, enc, classes, path):
            md += [f"![{ENCS[enc]}]({path})", ""]
    paths = per_phoneme(runs, classes, fig_dir / "control")
    if paths:
        md += ["Per phoneme: " + ", ".join(f"[/{p.stem.lower()}/]({p})" for p in paths), ""]
    text = "\n".join(md) + "\n"
    if a.md:
        Path(a.md).write_text(text)
        Path(a.md).with_suffix(".json").write_text(json.dumps(rows_json, indent=1))
    print(text)


if __name__ == "__main__":
    main()
