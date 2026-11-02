"""Summary figures for the project report (PROJECT_REPORT.md).

    python -m analysis.report_figures --runs ~/SAL_Project/runs   # -> analysis/results/phase2/figures/report/

efficiency.png    share of the full-rank test macro-F1 recovered against the share of encoder
                  parameters trained (log axis), one line per task, one panel per front end.
                  LoRA ranks: mean over the four conditions of LoRA / full rank (same condition);
                  head only: head (base) / full rank (base); full rank is 100% by definition.
manner_f1.png     phoneme test F1 by manner class (rows) for head only, LoRA r8-r256 and full rank
                  (columns), fbank, mean over conditions (head only: base), from confusion.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.rank_plot import RANKS, collect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "results" / "phase2" / "figures" / "report"
CONDS = ["base", "mrec", "vicreg", "vicreg_mrec"]
ENCODER = {"fbank": 102.29e6, "patch": 101.50e6}  # full-rank trainable encoder parameters
LORA_PER_RANK = 32768                            # attention q, k, v, o of 4 blocks: 4 x 4 x 2 x 1024
TASKS = {"phoneme": "Phoneme", "intonation": "Intonation", "emotion": "Emotion", "speaker_id": "Speaker ID"}
# Reference palette (dataviz skill, categorical slots 1-4, light mode)
COLOUR = {"phoneme": "#2a78d6", "intonation": "#eb6834", "emotion": "#1baf7a", "speaker_id": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HEAD_X = 0.08  # stand-in position of "0 trained" on the log axis


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def efficiency(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)
    table = {}
    for ax, fe in zip(axes, ("fbank", "patch")):
        style(ax)
        ax.axhline(100, color=INK2, lw=1, ls="--")
        ax.axhline(80, color=INK2, lw=0.8, ls=":")
        ax.plot([20], [80], marker="*", ms=14, color=INK, ls="none")
        ax.annotate("proposal's expectation:\n80% of full rank from 20%", (20, 80), (9, 68), fontsize=8,
                    color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
        for task in TASKS:
            full = {c: res[(task, fe, "full", c)] for c in CONDS}
            xs = [HEAD_X] + [100 * LORA_PER_RANK * r / ENCODER[fe] for r in RANKS] + [100]
            ys = [100 * res[(task, fe, "head", "base")] / full["base"]]
            ys += [100 * np.mean([res[(task, fe, r, c)] / full[c] for c in CONDS]) for r in RANKS]
            ys += [100]
            table[(task, fe)] = ys
            c = COLOUR[task]
            ax.plot(xs[:-1], ys[:-1], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
            ax.plot(xs[-2:], ys[-2:], color=c, lw=1.0, ls=(0, (2, 2)), alpha=0.6, zorder=2)  # gap: no runs between r256 and full
            ax.text(xs[-2] * 1.12, ys[-2], f"{TASKS[task]} {ys[-2]:.0f}%", color=INK, fontsize=8.5, va="center",
                    bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.9}, zorder=5)
        ax.plot([100], [100], marker="o", ms=7, color=INK, ls="none", zorder=4)
        ax.text(100, 102, "full rank\n(100% trained)", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(0.055, 260)
        ax.set_ylim(55, 112)
        ticks = [HEAD_X, 0.26, 1.03, 4.1, 8.2, 20, 100]
        ax.set_xticks(ticks, ["0\n(head only)", "0.26\n(r8)", "1.0\n(r32)", "4.1\n(r128)", "8.2\n(r256)", "20", "100"])
        ax.minorticks_off()
        ax.set_xlabel("encoder parameters trained (% of the encoder, log scale)", color=INK2, fontsize=9)
        ax.set_title(f"{fe} front end", fontsize=10, color=INK)
        ax.axvspan(0.055, 0.14, color="#f2f1ee", zorder=0)  # marks the broken axis at "0"
    axes[0].set_ylabel("test macro-F1, % of full rank", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], color=COLOUR[t], lw=2, marker="o", label=TASKS[t]) for t in TASKS]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("How much of full-rank performance a small trained fraction of the frozen random encoder recovers",
                 fontsize=11, color=INK)
    fig.savefig(out / "efficiency.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return table


def manner(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conf = json.loads((ROOT / "analysis" / "results" / "phase2" / "confusion.json").read_text())["phoneme"]
    groups = ["liquid", "fricative", "glide", "nasal", "stop", "affricate", "vowel"]
    cols = ["head"] + [f"lora_r{r}" for r in RANKS] + ["full"]
    names = ["head only"] + [f"r{r}" for r in RANKS] + ["full rank"]
    val = np.array([[conf["fbank/head/base"]["group_f1"]["manner"][g] if m == "head" else
                     np.mean([conf[f"fbank/{m}/{c}"]["group_f1"]["manner"][g] for c in CONDS]) for m in cols]
                    for g in groups])
    fig, ax = plt.subplots(figsize=(9.5, 4.2), constrained_layout=True)
    im = ax.imshow(val, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(cols)):
            ax.text(j, i, f"{val[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if val[i, j] > 0.74 else INK)
    ax.set_xticks(range(len(cols)), names, fontsize=9, color=INK2)
    ax.set_yticks(range(len(groups)), groups, fontsize=9, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(groups) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.set_xlabel("model (LoRA: mean of the four conditions)", fontsize=9, color=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("test F1 of the class's phones (fbank)", fontsize=8, color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Phoneme F1 by manner of articulation, rows ordered by F1 at LoRA r8", fontsize=10, color=INK)
    fig.savefig(out / "manner_f1.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return dict(zip(groups, val.round(3).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(Path.home() / "SAL_Project" / "runs"))
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = efficiency(collect(Path(args.runs)), out)
    for (task, fe), ys in table.items():
        print(task, fe, " ".join(f"{y:.1f}" for y in ys))
    print(json.dumps(manner(out)))


if __name__ == "__main__":
    main()
