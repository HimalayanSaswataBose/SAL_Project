"""Test macro-F1 against LoRA rank (log2 axis), one graph per task, head only and full rank as lines.

    python -m analysis.rank_plot --runs ~/SAL_Project/runs     # -> analysis/results/phase2/figures/rank_<task>.png

Per front end: the four conditions as thin lines with markers, their mean as a thick line; full rank
as a dashed line (mean of the four conditions, band = their range); head only (base) as a dotted
line. Vertical guides at r = 512, where a rank-r update of a 1024 x 1024 attention matrix has as many
parameters as the matrix (2 * 1024 * r = 1024^2), and r = 1024, the matrix's own rank, the highest
rank LoRA can usefully take.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RANKS = [8, 16, 32, 64, 128, 256]
CONDS = {"base": ("b", "o"), "mrec": ("m", "s"), "vicreg": ("v", "^"), "vicreg_mrec": ("vm", "D")}
FRONT = {"fbank": "#2f6db5", "patch": "#d9822b"}
TITLE = {"phoneme": "Phoneme (39 classes, LibriSpeech)", "intonation": "Intonation (fall / level / rise)",
         "emotion": "Emotion (CREMA-D, 6 classes)", "speaker_id": "Speaker ID (209 speakers)"}


def collect(runs):
    res = {}
    for task in TITLE:
        for fe, enc in (("fbank", "d1024_L4"), ("patch", "d1024_L4_patch")):
            dirs = [runs / task / enc] + ([runs / "pilot_frontends" / task / enc] if task == "phoneme" else [])
            for d in dirs:
                for f in d.glob("*/results.json"):
                    name = f.parent.name
                    if task != "phoneme" and not (name.endswith("_lr3e-4") and ("_pitch" in name) == (task != "speaker_id")):
                        continue
                    if task == "phoneme" and "lr" in name.split("_s0")[-1]:
                        continue
                    m = re.match(r"(lora_r(\d+)|full|head)_s0_?(.*)$", name)
                    cond = re.sub(r"_?(pitch|lr3e-4)_?", "", m.group(3)) or "base"
                    key = int(m.group(2)) if m.group(2) else m.group(1)
                    res[(task, fe, key, cond)] = json.loads(f.read_text())["test"]["macro_f1"]
    return res


def plot(res, task, ax):
    x = np.log2(RANKS)
    for fe, colour in FRONT.items():
        means = []
        for cond, (short, marker) in CONDS.items():
            y = [res[(task, fe, r, cond)] for r in RANKS]
            ax.plot(x, y, color=colour, lw=0.6, alpha=0.45, marker=marker, ms=3.5)
            means.append(y)
        ax.plot(x, np.mean(means, 0), color=colour, lw=2.2, label=f"LoRA, {fe} (mean of 4 conditions)")
        full = [res[(task, fe, "full", c)] for c in CONDS]
        ax.axhspan(min(full), max(full), color=colour, alpha=0.10, lw=0)
        ax.axhline(np.mean(full), color=colour, ls="--", lw=1.5, label=f"full rank, {fe} ({np.mean(full):.3f})")
        head = res[(task, fe, "head", "base")]
        ax.axhline(head, color=colour, ls=":", lw=1.5, label=f"head only, {fe} ({head:.3f})")
    for r, txt in ((512, "r = 512: params = attention matrix"), (1024, "r = 1024: full rank of the matrix")):
        ax.axvline(np.log2(r), color="#888", ls="-.", lw=0.8)
        ax.text(np.log2(r) - 0.08, 0.02, txt, rotation=90, transform=ax.get_xaxis_transform(), ha="right",
                va="bottom", fontsize=7, color="#666")
    ax.set_xticks(list(x) + [9, 10], [f"{int(v)}\n(r{2 ** int(v)})" for v in list(x) + [9, 10]], fontsize=8)
    ax.set_xlim(2.6, 10.3)
    ax.set_xlabel("log2(LoRA rank)")
    ax.set_ylabel("test macro-F1")
    ax.set_title(TITLE[task], fontsize=10)
    ax.grid(alpha=0.25)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2" / "figures"))
    args = p.parse_args()
    res = collect(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cond_handles = [Line2D([], [], color="#555", lw=0.6, marker=m, ms=4, label=f"condition {s}")
                    for s, m in CONDS.values()]
    for task in TITLE:
        fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
        plot(res, task, ax)
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=h + cond_handles, fontsize=7, loc="best", ncol=2)
        fig.savefig(out / f"rank_{task}.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for ax, task in zip(axes.flat, TITLE):
        plot(res, task, ax)
    h, _ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles=h + cond_handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(out / "rank_all_tasks.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/rank_*.png")


if __name__ == "__main__":
    main()
