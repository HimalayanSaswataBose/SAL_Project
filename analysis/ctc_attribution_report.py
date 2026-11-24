"""Tables for analysis/ctc_attribution.py: the Phase 1 phoneme attribution tables (PROJECT_REPORT.md 5.6.2) for
every architecture of the phoneme-recognition protocol, and which attribution method localises the phone.

    python -m analysis.ctc_attribution_report OUT [--md FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.attribution import mel_centres_hz

ARCH = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "hubert_base": "HuBERT",
        "hubert_base_mel": "MelHuBERT", "tera_large_s2": "TERA-20ms", "vit_base_s2": "ViT-20ms",
        "d1024_L4_hubertfe": "Conformer on HuBERT's convs"}
MODE_ORDER = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
MAP_NAME = {"cam": "Grad-CAM", "hires": "HiResCAM", "layercam": "LayerCAM", "gxi": "grad x input", "ig": "IG"}
REGIONS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]
GROUPS = {"vowel": None, "sibilant": {"S", "Z", "SH", "ZH"}, "nasal": {"M", "N", "NG"},
          "stop": {"P", "B", "T", "D", "K", "G"}}


def load(out):
    rows = []
    for f in sorted(Path(out).glob("*/*.json")):
        s = json.loads(f.read_text())
        mode = f.stem.split("_s")[0]
        rows.append((f.parent.name, mode, s, f.with_suffix(".npz")))
    key = lambda r: (list(ARCH).index(r[0]) if r[0] in ARCH else 99, MODE_ORDER.index(r[1]) if r[1] in MODE_ORDER else 99)
    return sorted(rows, key=key)


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def mode_label(m):
    return {"head": "head only", "full": "full rank"}.get(m, m.replace("lora_r", "LoRA r"))


def tables(rows, classes):
    md = []
    md += ["### Recognition, emission timing and occlusion", "",
           "Recognised: greedy decoding emits the phone within 50 ms of its MFA segment. Emitted inside: the forced "
           "alignment places the phone's emission inside its segment (+-20 ms). Occlusion (Phase 1's test, setting "
           "frames to the training mean / silence): share still recognised with the phone removed, or with "
           "everything but the phone +-20 ms removed.", "",
           "| model | mode | recognised | emitted inside | phone removed | context removed |", "|---|---|---|---|---|---|"]
    for enc, mode, s, _ in rows:
        md.append(f"| {ARCH.get(enc, enc)} | {mode_label(mode)} | {fmt(s['recognised'])} | {fmt(s['spike_inside'])} | "
                  f"{fmt(s['occ_phone'])} | {fmt(s['occ_context'])} |")
    for m in ("cam", "hires", "layercam", "gxi", "ig"):
        if not any(f"{m}_density" in s for _, _, s, _ in rows):
            continue
        md += ["", f"### Where in time: {MAP_NAME[m]}", "",
               "Density of the map per 10 ms frame relative to an even spread over the utterance (Phase 1's measure), "
               "the share more than 300 ms from the phone, the pointing game (the map's maximum within 50 ms of the "
               "phone) and the share of items whose map is empty.", "",
               "| model | mode | inside the phone | <= 50 ms | 60-150 ms | share > 300 ms | pointing | empty |",
               "|---|---|---|---|---|---|---|---|"]
        for enc, mode, s, _ in rows:
            d = s.get(f"{m}_density")
            if d is None:
                continue
            md.append(f"| {ARCH.get(enc, enc)} | {mode_label(mode)} | {d[0]:.1f}x | {d[1]:.1f}x | {d[2]:.1f}x | "
                      f"{fmt(s.get(f'{m}_far_share'))} | {fmt(s.get(f'{m}_point'))} | {fmt(s.get(f'{m}_empty'))} |")
    md += ["", "### Faithfulness: deleting what each map points at", "",
           "Drop of the phone's logit when the utterance's top 10% of frames by the map are set to the mean / silence, "
           "and when 10% random frames are (higher = the map found frames the prediction depends on).", "",
           "| model | mode | random | " + " | ".join(MAP_NAME[m] for m in ("cam", "hires", "layercam", "gxi", "ig")) + " |",
           "|---|---|---|---|---|---|---|---|"]
    for enc, mode, s, _ in rows:
        md.append(f"| {ARCH.get(enc, enc)} | {mode_label(mode)} | {fmt(s.get('del_rand'))} | "
                  + " | ".join(fmt(s.get(f"del_{m}")) for m in ("cam", "hires", "layercam", "gxi", "ig")) + " |")
    md += frequency(rows, classes)
    return md


def frequency(rows, classes):
    hz = np.array(mel_centres_hz())
    region = [np.flatnonzero((hz >= a) & (hz < b)) for a, b in REGIONS]
    from common.phonetics import VOWELS
    member = {g: (set(VOWELS) if v is None else v) for g, v in GROUPS.items()}
    md = ["", "### Where in frequency, inside the phone (+-2 frames)", "",
          "Share of each map's mass per frequency region, and its mean per-item correlation with the segment's own mean "
          "log-mel (Phase 1's measure). Only maps with a frequency axis: grad x input on log-mel inputs, and the CAMs "
          "of front ends that keep one (the Conformers, ViT-20ms).", ""]
    for m in ("hires", "gxi", "ig", "cam"):
        lines = []
        for enc, mode, s, npz in rows:
            z = np.load(npz)
            if f"{m}_bands" not in z.files:
                continue
            bands, spec, y = z[f"{m}_bands"], z["seg_spectrum"], z["items"][:, 4]
            if np.isnan(bands).all():
                continue
            for g, phones in member.items():
                sel = np.array([classes[v] in phones for v in y]) & ~np.isnan(bands[:, 0])
                if not sel.any():
                    continue
                share = [float(np.nanmean(bands[sel][:, r].sum(1))) for r in region]
                corr = [np.corrcoef(b, sp)[0, 1] for b, sp in zip(bands[sel], spec[sel]) if b.std() > 0]
                lines.append(f"| {ARCH.get(enc, enc)} | {mode_label(mode)} | {g} ({sel.sum()}) | "
                             + " | ".join(f"{v:.2f}" for v in share) + f" | {np.nanmean(corr):.2f} |")
        if lines:
            md += [f"**{MAP_NAME[m]}**", "", "| model | mode | group (n) | < 500 Hz | 0.5-1 kHz | 1-2 kHz | 2-4 kHz | "
                   "4-8 kHz | correlation with the segment's spectrum |", "|---|---|---|---|---|---|---|---|---|"] + lines + [""]
    return md


def figures(rows, classes, out_dir, mode="lora_r64"):
    """One figure per saved example item: rows = architectures at one mode; columns = the log-mel with the phone's
    segment, Grad-CAM, HiResCAM and grad x input over time (each scaled to its own maximum)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = [r for r in rows if r[1] == mode]
    if not pick:
        return []
    zs = {enc: np.load(npz) for enc, _, _, npz in pick}
    keys = sorted({k.split("_")[0] for z in zs.values() for k in z.files if k.startswith("ex") and k.endswith("_mel")})
    paths = []
    for key in keys:
        k = int(key[2:])
        encs = [e for e in zs if f"{key}_mel" in zs[e].files]
        if not encs:
            continue
        u, j, s, e, y = zs[encs[0]]["items"][k]
        lo, hi = max(0, s - 60), e + 60
        fig, axes = plt.subplots(len(encs), 4, figsize=(13, 1.6 * len(encs)), squeeze=False)
        for r, enc in enumerate(encs):
            z = zs[enc]
            mel = z[f"{key}_mel"].astype(np.float32)[lo:hi]
            for c, (m, title) in enumerate([("mel", "log-mel"), ("cam", "Grad-CAM"), ("hires", "HiResCAM"),
                                            ("gxi", "grad x input")]):
                ax = axes[r][c]
                if m == "mel":
                    ax.imshow(mel.T, origin="lower", aspect="auto", cmap="magma")
                elif f"{key}_{m}" in z.files:
                    g = z[f"{key}_{m}"].astype(np.float32)[lo:hi]
                    if g.ndim == 2:
                        ax.imshow(g.T, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=max(g.max(), 1e-9))
                    else:
                        ax.plot(np.arange(len(g)), g / max(g.max(), 1e-9), lw=0.8, color="black")
                        ax.set_xlim(0, len(g))
                ax.axvspan(s - lo - 0.5, e - lo - 0.5, color="#1f77b4", alpha=0.15)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=8)
                if c == 0:
                    ax.set_ylabel(ARCH.get(enc, enc), fontsize=7)
        fig.suptitle(f"/{classes[y]}/ (utterance {u}, frames {s}-{e}); {mode_label(mode)}; shaded: the MFA segment", fontsize=9)
        fig.tight_layout()
        path = Path(out_dir) / f"example_{classes[y]}_{key}_{mode}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--md", default=None)
    p.add_argument("--figures", default=None, help="folder for example figures")
    a = p.parse_args()
    from common.data import task_meta
    classes = task_meta("phoneme_ctc")["classes"]
    rows = load(a.out)
    md = ["# Phoneme-level attribution of the CTC phoneme-recognition models", ""] + tables(rows, classes)
    text = "\n".join(md) + "\n"
    if a.figures:
        Path(a.figures).mkdir(parents=True, exist_ok=True)
        for mode in ("lora_r64", "full"):
            for path in figures(rows, classes, a.figures, mode):
                md.append(f"![{path.stem}]({path})")
        text = "\n".join(md) + "\n"
    if a.md:
        Path(a.md).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
