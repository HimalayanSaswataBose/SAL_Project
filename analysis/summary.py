"""Aggregate the attribution outputs (analysis/attribution.py) into tables and figures.

    python -m analysis.summary --att ~/SAL_Project/runs/attribution   # -> reports/phase2/attribution.json, figures

Per task, front end and model:
  - spectral profile: the share of |IG| on each mel bin (each item normalised to 1, then averaged),
    overall and per class (phoneme: per manner class); summarised by frequency region
    (< 500 Hz, 0.5-1, 1-2, 2-4, 4-8 kHz);
  - temporal profile: phoneme, the share of |IG| inside the target segment and at 1-5 / 6-15 / 16-30 /
    > 30 frames from it; utterance tasks, the share in each tenth of the item and in the final 300 ms;
  - pitch share of |IG| (intonation, emotion) and the accuracy with pitch or mel removed;
  - occlusion: accuracy after setting each 10-bin mel band to the baseline;
  - agreement: Spearman correlation, per model, between the IG and Grad-CAM spectral profiles (80 bins)
    and between the IG band mass and the occlusion score drop (8 bands);
  - sanity: IG mass on bin 79, which the fbank front end never reads, and IG completeness gaps.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.attribution import MEL_BANDS, TASKS, mel_centres_hz
from common.cli import encoder_dir
from common.phonetics import MANNER, MANNERS, PHONES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["head", "lora_r8", "lora_r64", "lora_r256", "full"]
LABEL = {"head": "head only", "lora_r8": "LoRA r8", "lora_r64": "LoRA r64", "lora_r256": "LoRA r256",
         "full": "full rank"}
COLOURS = {"head": "#9a9a9a", "lora_r8": "#7fb3e6", "lora_r64": "#3b7dd8", "lora_r256": "#1b3f8f",
           "full": "#d0342c"}
REGIONS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load(att, task, frontend, model):
    d = Path(att) / task / encoder_dir("d1024_L4", frontend)
    if not (d / f"{model}.npz").exists():
        return None, None
    return np.load(d / f"{model}.npz"), json.loads((d / f"{model}.json").read_text())


def group_of(task, classes):
    """Class -> group used for per-group spectral profiles."""
    if task == "phoneme":
        return [MANNER[c] for c in classes], MANNERS
    if task == "speaker_id":
        return ["all"] * len(classes), ["all"]
    return list(classes), list(classes)


def summarise(att):
    hz = np.array(mel_centres_hz())
    region_of = np.digitize(hz, [r[1] for r in REGIONS[:-1]])
    out = {}
    for task in TASKS:
        for fe in ("fbank", "patch"):
            for m in MODELS:
                z, info = load(att, task, fe, m)
                if z is None:
                    continue
                classes = info["classes"]
                groups, order = group_of(task, classes)
                lab = z["labels"]
                ig, cam = z["ig_bands"].astype(float), z["cam_bands"].astype(float)
                mel = ig[:, :80] / np.maximum(ig[:, :80].sum(1, keepdims=True), 1e-12)
                rec = {"n": int(len(lab)), "accuracy_on_items": info["accuracy_on_items"],
                       "verify": info.get("verify"), "ig_gap_median": info["ig_completeness_gap"]["median"],
                       "spectrum": mel.mean(0).round(5).tolist(),
                       "regions": {f"{a}-{b}": float(mel[:, region_of == k].sum(1).mean()) for k, (a, b) in enumerate(REGIONS)},
                       "bin79_share": float(mel[:, 79].mean()),
                       "pitch_share": info["pitch_share_ig"], "occlusion": info["occlusion"]}
                rec["by_group"] = {}
                g_arr = np.array([groups[y] for y in lab])
                for g in order:
                    sel = g_arr == g
                    if sel.any():
                        rec["by_group"][g] = {"n": int(sel.sum()), "spectrum": mel[sel].mean(0).round(5).tolist(),
                                              "regions": {f"{a}-{b}": float(mel[sel][:, region_of == k].sum(1).mean())
                                                          for k, (a, b) in enumerate(REGIONS)}}
                tm = z["ig_time"].astype(float)            # (items, bins, [mass share, frames])
                mass, frames = tm[..., 0], tm[..., 1]
                total = frames[:, :10].sum(1, keepdims=True) if TASKS[task][0] != "segment" else frames.sum(1, keepdims=True)
                # density: share of |IG| per share of frames (1 = spread evenly over the item)
                dens = np.divide(mass, frames / total, out=np.full_like(mass, np.nan), where=frames > 0)
                names = (["inside", "1-5", "6-15", "16-30", ">30"] if TASKS[task][0] == "segment"
                         else [f"tenth{k + 1}" for k in range(10)] + ["final_300ms"])
                tstat = lambda sel: {n: {"share": round(float(mass[sel, k].mean()), 4),
                                         "density": round(float(np.nanmean(dens[sel, k])), 3)}
                                     for k, n in enumerate(names)}
                rec["temporal"] = tstat(np.ones(len(lab), bool))
                rec["temporal_by_group"] = {g: tstat(g_arr == g) for g in order if (g_arr == g).any()}
                cam_mel = cam[:, :80] / np.maximum(cam[:, :80].sum(1, keepdims=True), 1e-12)
                drops = [info["occlusion"][f"mel_{a}-{b}"]["score_drop"] for a, b in MEL_BANDS]
                band_ig = [mel[:, a:b].sum(1).mean() for a, b in MEL_BANDS]
                rec["agreement"] = {"ig_vs_gradcam_spectrum": spearman(mel.mean(0), cam_mel.mean(0)),
                                    "ig_vs_occlusion_bands": spearman(band_ig, drops)}
                out[f"{task}/{fe}/{m}"] = rec
    return out


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    hz = np.array(mel_centres_hz())
    for task in TASKS:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True, constrained_layout=True)
        for ax, fe in zip(axes, ("fbank", "patch")):
            for m in MODELS:
                r = res.get(f"{task}/{fe}/{m}")
                if r:
                    ax.plot(hz, r["spectrum"], color=COLOURS[m], label=LABEL[m], lw=1.3)
            ax.set_xscale("log")
            ax.set_xlabel("mel bin centre (Hz)")
            ax.set_title(f"{task} ({fe}): share of |IG| per mel bin", fontsize=9)
        axes[0].set_ylabel("share of |IG|")
        axes[0].legend(fontsize=7)
        fig.savefig(out / f"{task}_spectrum.png", dpi=130)
        plt.close(fig)
        groups = [g for g in res.get(f"{task}/fbank/full", {}).get("by_group", {})]
        if len(groups) > 1:
            fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), constrained_layout=True)
            for row, fe in enumerate(("fbank", "patch")):
                for ax, m in zip(axes[row], ("head", "lora_r8", "full")):
                    r = res.get(f"{task}/{fe}/{m}")
                    if not r:
                        continue
                    mat = np.array([r["by_group"][g]["spectrum"] for g in groups])
                    mat = mat / mat.max(1, keepdims=True)
                    ax.pcolormesh(hz, np.arange(len(groups) + 1), mat, cmap="viridis", shading="flat")
                    ax.set_xscale("log")
                    ax.set_yticks(np.arange(len(groups)) + 0.5, groups)
                    ax.set_title(f"{task} {LABEL[m]} ({fe}): |IG| per mel bin, row max = 1", fontsize=8)
                    ax.set_xlabel("Hz")
            fig.savefig(out / f"{task}_spectrum_by_class.png", dpi=130)
            plt.close(fig)
        # occlusion: accuracy after removing each band
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True, constrained_layout=True)
        for ax, fe in zip(axes, ("fbank", "patch")):
            for m in MODELS:
                r = res.get(f"{task}/{fe}/{m}")
                if not r:
                    continue
                occ = r["occlusion"]
                ax.plot(range(len(MEL_BANDS)), [occ["none"]["accuracy"] - occ[f"mel_{a}-{b}"]["accuracy"]
                                                for a, b in MEL_BANDS], "o-", color=COLOURS[m], label=LABEL[m], ms=3)
            ax.set_xticks(range(len(MEL_BANDS)), [f"{hz[a]:.0f}-\n{hz[b - 1]:.0f}" for a, b in MEL_BANDS], fontsize=7)
            ax.set_title(f"{task} ({fe}): accuracy lost when a mel band is set to the mean", fontsize=9)
            ax.set_xlabel("band (Hz)")
        axes[0].set_ylabel("accuracy drop")
        axes[0].legend(fontsize=7)
        fig.savefig(out / f"{task}_occlusion_bands.png", dpi=130)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--att", default=str(ROOT / "runs" / "attribution"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase2"))
    args = p.parse_args()
    res = summarise(args.att)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "attribution.json").write_text(json.dumps(res, indent=1))
    figures(res, out / "figures")
    for k, r in res.items():
        line = f"{k:28s} acc {r['accuracy_on_items']:.3f} regions " + " ".join(f"{v:.2f}" for v in r["regions"].values())
        tk = "inside" if "inside" in r["temporal"] else "final_300ms"
        line += f" | {tk} share {r['temporal'][tk]['share']:.3f} density {r['temporal'][tk]['density']:.2f}"
        if r["pitch_share"] is not None:
            line += f" | pitch {r['pitch_share']:.2f}"
        line += f" | agree IG-CAM {r['agreement']['ig_vs_gradcam_spectrum']:.2f} IG-occ {r['agreement']['ig_vs_occlusion_bands']:.2f}"
        print(line)


if __name__ == "__main__":
    main()
