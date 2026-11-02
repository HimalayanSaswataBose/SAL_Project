"""Aggregate the attribution outputs (analysis/attribution.py) into tables and figures.

    python -m analysis.summary --att ~/SAL_Project/runs/attribution   # -> analysis/results/phase2/attribution.json, figures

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
from common.phonetics import MANNER, MANNERS, PHONES  # noqa: F401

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
                if "ig_seg_bands" in z.files:  # phoneme: inside the target segment only
                    rec["in_segment"] = {}
                    for name in ("ig_seg_bands", "grad_seg_bands", "x_seg_bands"):
                        arr = z[name].astype(float)[:, :80]
                        arr = arr / np.maximum(arr.sum(1, keepdims=True), 1e-12)
                        overall = arr.mean(0)
                        per = {}
                        for g in order:
                            sel = g_arr == g
                            if sel.any():
                                prof = arr[sel].mean(0)
                                per[g] = {"n": int(sel.sum()), "spectrum": prof.round(5).tolist(),
                                          "regions": {f"{a}-{b}": float(prof[region_of == k].sum()) for k, (a, b) in enumerate(REGIONS)},
                                          "ratio_to_mean": {f"{a}-{b}": float(prof[region_of == k].sum() / overall[region_of == k].sum())
                                                            for k, (a, b) in enumerate(REGIONS)}}
                        rec["in_segment"][name.replace("_seg_bands", "")] = {"overall": overall.round(5).tolist(), "by_group": per}
                cam_mel = cam[:, :80] / np.maximum(cam[:, :80].sum(1, keepdims=True), 1e-12)
                drops = [info["occlusion"][f"mel_{a}-{b}"]["score_drop"] for a, b in MEL_BANDS]
                band_ig = [mel[:, a:b].sum(1).mean() for a, b in MEL_BANDS]
                rec["agreement"] = {"ig_vs_gradcam_spectrum": spearman(mel.mean(0), cam_mel.mean(0)),
                                    "ig_vs_occlusion_bands": spearman(band_ig, drops)}
                out[f"{task}/{fe}/{m}"] = rec
    return out


SEG_GROUPS = {"vowel": None, "stop": None, "fricative": None, "nasal": None, "liquid": None, "glide": None,
              "sibilant": ["S", "Z", "SH", "ZH"], "non-sibilant fricative": ["F", "V", "TH", "DH", "HH"]}


def segment_spectra(att):
    """Phoneme only, from the stored example maps (3 per phone): the share of |IG| per mel bin inside
    the target segment (+-2 frames), per articulatory group, against the segment's own input (mean
    normalised log-mel, i.e. its spectrum relative to average training speech)."""
    hz = np.array(mel_centres_hz())
    region_of = np.digitize(hz, [r[1] for r in REGIONS[:-1]])
    out = {}
    for fe in ("fbank", "patch"):
        for m in MODELS:
            z, info = load(att, "phoneme", fe, m)
            if z is None:
                continue
            classes = info["classes"]
            prof, inp, grp = [], [], []
            for i in z["example_index"]:
                s, e = z["segs"][i]
                ig = np.abs(z[f"ex{i}_ig"].astype(np.float32)[max(0, s - 2): e + 2, :80]).sum(0)
                prof.append(ig / max(ig.sum(), 1e-12))
                inp.append(z[f"ex{i}_feats"].astype(np.float32)[s:e, :80].mean(0))
                grp.append(classes[int(z["labels"][i])])
            prof, inp, grp = np.array(prof), np.array(inp), np.array(grp)
            rec = {}
            for g, members in SEG_GROUPS.items():
                sel = np.isin(grp, members) if members else np.array([MANNER[c] == g for c in grp])
                if not sel.any():
                    continue
                pg, ig_in = prof[sel].mean(0), inp[sel].mean(0)
                rec[g] = {"n": int(sel.sum()), "spectrum": pg.round(5).tolist(), "input": ig_in.round(3).tolist(),
                          "regions": {f"{a_}-{b_}": float(pg[region_of == k].sum()) for k, (a_, b_) in enumerate(REGIONS)},
                          "corr_with_input": float(np.corrcoef(pg, ig_in)[0, 1])}
            out[f"{fe}/{m}"] = rec
    return out


def energy_split(att, quarter=0.25):
    """From the stored example maps: the share of |IG| on low-energy frames (frame energy, the mean
    normalised log-mel, in the bottom quarter of the item's own range: pauses and silence; relative,
    because CREMA-D and LibriSpeech differ in background level) against the share of such frames. A
    ratio above 1 means the model draws on non-speech more than its duration implies."""
    out = {}
    for task in TASKS:
        for fe in ("fbank", "patch"):
            for m in MODELS:
                z, _ = load(att, task, fe, m)
                if z is None:
                    continue
                mass, frames = [], []
                for i in z["example_index"]:
                    x = z[f"ex{i}_feats"].astype(np.float32)[:, :80]
                    a_ = np.abs(z[f"ex{i}_ig"].astype(np.float32)).sum(1)
                    en = x.mean(1)
                    low = en < en.min() + quarter * (en.max() - en.min())
                    mass.append(a_[low].sum() / max(a_.sum(), 1e-12))
                    frames.append(low.mean())
                mass, frames = float(np.mean(mass)), float(np.mean(frames))
                out[f"{task}/{fe}/{m}"] = {"n": int(len(z["example_index"])), "ig_share_low_energy": round(mass, 4),
                                           "frame_share_low_energy": round(frames, 4),
                                           "ratio": round(mass / frames, 3) if frames else None}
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
                    ax.pcolormesh(hz, np.arange(len(groups)), mat, cmap="viridis", shading="nearest")
                    ax.set_xscale("log")
                    ax.set_yticks(np.arange(len(groups)), groups)
                    ax.set_title(f"{task} {LABEL[m]} ({fe}): |IG| per mel bin, row max = 1", fontsize=8)
                    ax.set_xlabel("Hz")
            fig.savefig(out / f"{task}_spectrum_by_class.png", dpi=130)
            plt.close(fig)
        if task == "phoneme" and "phoneme_segment_spectra" in res:
            seg = res["phoneme_segment_spectra"]
            groups_ = list(SEG_GROUPS)
            fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True, constrained_layout=True)
            for ax, g in zip(axes.flat, groups_):
                for m in MODELS:
                    r = seg.get(f"fbank/{m}", {}).get(g)
                    if r:
                        ax.plot(hz, r["spectrum"], color=COLOURS[m], lw=1.2, label=LABEL[m])
                r = seg.get("fbank/full", {}).get(g)
                if r:
                    ax2 = ax.twinx()
                    ax2.plot(hz, r["input"], color="#555", lw=1.0, ls=":", label="input (z-scored log-mel)")
                    ax2.set_yticks([])
                    ax.set_title(f"{g} (n = {r['n']})", fontsize=9)
                ax.set_xscale("log")
            axes[0, 0].legend(fontsize=7)
            axes[0, 0].set_ylabel("share of |IG| inside the segment")
            axes[1, 0].set_ylabel("share of |IG| inside the segment")
            for ax in axes[1]:
                ax.set_xlabel("Hz")
            fig.suptitle("phoneme (fbank): where in frequency each model's attribution falls inside the target phone; "
                         "dotted: the segment's own spectrum relative to average speech", fontsize=9)
            fig.savefig(out / "phoneme_segment_spectra_fbank.png", dpi=130)
            plt.close(fig)
        r_full = res.get(f"{task}/fbank/full", {})
        if "in_segment" in r_full:
            groups = list(r_full["in_segment"]["ig"]["by_group"])
            models = ("head", "lora_r8", "lora_r256", "full")
            for fe in ("fbank", "patch"):
                fig, axes = plt.subplots(3, 4, figsize=(17, 9.5), constrained_layout=True, sharex=True, sharey=True)
                for row, (kind, what) in enumerate((("ig", "|IG|"), ("grad", "|gradient| (sensitivity)"),
                                                    ("x", "|input| (normalised log-mel)"))):
                    for col, m in enumerate(models):
                        r = res.get(f"{task}/{fe}/{m}")
                        ax = axes[row, col]
                        if not r or "in_segment" not in r:
                            continue
                        d = r["in_segment"][kind]
                        mat = np.log2(np.array([d["by_group"][g]["spectrum"] for g in groups]) / np.array(d["overall"])[None, :])
                        im = ax.pcolormesh(hz, np.arange(len(groups) + 1), mat, cmap="RdBu_r", vmin=-1, vmax=1, shading="flat")
                        ax.set_xscale("log")
                        ax.set_yticks(np.arange(len(groups)) + 0.5, groups)
                        ax.set_title(f"{what}, {LABEL[m]}", fontsize=8)
                        if row == 2:
                            ax.set_xlabel("mel bin centre (Hz)")
                fig.colorbar(im, ax=axes, shrink=0.6, label="log2(class profile / all-class mean)")
                fig.suptitle(f"Phoneme ({fe}): inside the target phone, which frequencies each manner class draws on")
                fig.savefig(out / f"phoneme_inseg_spectrum_{fe}.png", dpi=130)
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


BASELINES = ("zero", "silence", "blur")
TEMPORAL_NAMES = {"segment": ["inside", "1-5", "6-15", "16-30", ">30"],
                  "utterance": [f"tenth{k + 1}" for k in range(10)] + ["final_300ms"]}


def load_ig(att, task, frontend, model, baseline):
    """Per-item IG outputs for one baseline: <model>.npz for zero, <model>_ig_<baseline>.npz otherwise."""
    d = Path(att) / task / encoder_dir("d1024_L4", frontend)
    f = d / (f"{model}.npz" if baseline == "zero" else f"{model}_ig_{baseline}.npz")
    return np.load(f) if f.exists() else None


def baselines(att):
    """Compare the IG baselines (zero, silence, blur) over every sampled item: completeness gaps, temporal
    concentration, pitch share, low-energy share (all items; zero baseline only for the stored examples),
    and for phoneme the segment-restricted spectra per articulatory group with their correlation to the
    segment's own spectrum. Agreement: Pearson correlation of the per-item channel profiles between
    baselines (median over items)."""
    hz = np.array(mel_centres_hz())
    region_of = np.digitize(hz, [r[1] for r in REGIONS[:-1]])
    out = {}
    for task in TASKS:
        kind = TASKS[task][0]
        for fe in ("fbank", "patch"):
            for m in MODELS:
                zs = {b: load_ig(att, task, fe, m, b) for b in BASELINES}
                if any(z is None for z in zs.values()):
                    continue
                classes = json.loads((Path(att) / task / encoder_dir("d1024_L4", fe) / f"{m}.json").read_text())["classes"]
                groups, order = group_of(task, classes)
                rec = {}
                for b, z in zs.items():
                    tm = z["ig_time"].astype(float)
                    mass, frames = tm[..., 0], tm[..., 1]
                    total = frames.sum(1, keepdims=True) if kind == "segment" else frames[:, :10].sum(1, keepdims=True)
                    dens = np.divide(mass, frames / total, out=np.full_like(mass, np.nan), where=frames > 0)
                    r = {"gap_median": float(np.median(z["gap"])), "gap_p90": float(np.quantile(z["gap"], 0.9)),
                         "temporal": {n: {"share": round(float(mass[:, k].mean()), 4),
                                          "density": round(float(np.nanmean(dens[:, k])), 3)}
                                      for k, n in enumerate(TEMPORAL_NAMES[kind])}}
                    bands = z["ig_bands"].astype(float)
                    if TASKS[task][1]:
                        r["pitch_share"] = float(bands[:, 80:].sum(1).mean())
                    if "low_energy" in z.files:
                        le = z["low_energy"].astype(float)
                        r["low_energy"] = {"ig_share": float(le[:, 0].mean()), "frame_share": float(le[:, 1].mean()),
                                           "ratio": float(le[:, 0].mean() / max(le[:, 1].mean(), 1e-9))}
                    if kind == "segment" and "seg_bands" in z.files:
                        sb, si = z["seg_bands"].astype(float)[:, :80], z["seg_input"].astype(float)
                        sb = sb / np.maximum(sb.sum(1, keepdims=True), 1e-12)
                        g_arr = np.array([MANNER[classes[y]] for y in z["labels"]])
                        sib = np.isin([classes[y] for y in z["labels"]], ["S", "Z", "SH", "ZH"])
                        sel = {g: g_arr == g for g in order} | {"sibilant": sib}
                        r["segment_spectra"] = {
                            g: {"n": int(v.sum()), "spectrum": sb[v].mean(0).round(5).tolist(),
                                "regions": {f"{a_}-{b_}": float(sb[v][:, region_of == k].sum(1).mean())
                                            for k, (a_, b_) in enumerate(REGIONS)},
                                "corr_with_input": float(np.corrcoef(sb[v].mean(0), si[v].mean(0))[0, 1])}
                            for g, v in sel.items() if v.any()}
                    rec[b] = r
                prof = {b: zs[b]["ig_bands"].astype(float) for b in BASELINES}
                rec["agreement"] = {f"{a_}~{b_}": float(np.median([np.corrcoef(x, y)[0, 1]
                                                                    for x, y in zip(prof[a_], prof[b_])]))
                                    for a_, b_ in (("zero", "silence"), ("zero", "blur"), ("silence", "blur"))}
                out[f"{task}/{fe}/{m}"] = rec
    return out


def baseline_figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hz = np.array(mel_centres_hz())
    out.mkdir(parents=True, exist_ok=True)
    groups = ["vowel", "stop", "fricative", "sibilant", "nasal", "liquid", "glide"]
    for fe in ("fbank", "patch"):
        fig, axes = plt.subplots(len(BASELINES) - 1, len(groups), figsize=(24, 6.5), sharex=True, constrained_layout=True)
        for row, b in enumerate(("silence", "blur")):
            for col, g in enumerate(groups):
                ax = axes[row, col]
                for m in MODELS:
                    r = res.get(f"phoneme/{fe}/{m}", {}).get(b, {}).get("segment_spectra", {}).get(g)
                    if r:
                        ax.plot(hz, r["spectrum"], color=COLOURS[m], lw=1.1, label=LABEL[m])
                ax.set_xscale("log")
                if row == 0:
                    n = res.get(f"phoneme/{fe}/full", {}).get(b, {}).get("segment_spectra", {}).get(g, {}).get("n")
                    ax.set_title(f"{g} (n = {n})", fontsize=9)
                if col == 0:
                    ax.set_ylabel(f"IG from {b}\nshare of |IG| in the segment", fontsize=8)
                if row == 1:
                    ax.set_xlabel("Hz")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"phoneme ({fe}): frequency profile of |IG| inside the target phone (+-2 frames), every sampled "
                     "segment, two non-zero baselines", fontsize=10)
        fig.savefig(out / f"phoneme_segment_spectra_baselines_{fe}.png", dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4), constrained_layout=True)
    for ax, task in zip(axes, TASKS):
        x = np.arange(len(MODELS))
        for k, (fe, b, hatch) in enumerate([("fbank", "silence", ""), ("fbank", "blur", "//"),
                                             ("patch", "silence", ""), ("patch", "blur", "//")]):
            v = [res.get(f"{task}/{fe}/{m}", {}).get(b, {}).get("low_energy", {}).get("ratio", np.nan) for m in MODELS]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.2, color="#3b7dd8" if fe == "fbank" else "#d9822b", hatch=hatch,
                   edgecolor="white", label=f"{fe}, IG from {b}")
        ax.axhline(1, color="#555", lw=0.8, ls="--")
        ax.set_xticks(x, [LABEL[m] for m in MODELS], fontsize=8, rotation=20)
        ax.set_title(f"{task}: |IG| on low-energy frames / their share of frames", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.savefig(out / "low_energy_ratio_baselines.png", dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--att", default=str(ROOT / "runs" / "attribution"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2"))
    p.add_argument("--baselines", action="store_true",
                   help="only compare the IG baselines (zero, silence, blur) -> attribution_baselines.json")
    args = p.parse_args()
    if args.baselines:
        res = baselines(args.att)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "attribution_baselines.json").write_text(json.dumps(res, indent=1))
        baseline_figures(res, out / "figures")
        print(f"wrote {out / 'attribution_baselines.json'} ({len(res)} models)")
        return
    res = summarise(args.att)
    res["phoneme_segment_spectra"] = segment_spectra(args.att)
    res["low_energy"] = energy_split(args.att)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "attribution.json").write_text(json.dumps(res, indent=1))
    figures(res, out / "figures")
    for k, r in res.items():
        if k in ("phoneme_segment_spectra", "low_energy"):
            continue
        line = f"{k:28s} acc {r['accuracy_on_items']:.3f} regions " + " ".join(f"{v:.2f}" for v in r["regions"].values())
        tk = "inside" if "inside" in r["temporal"] else "final_300ms"
        line += f" | {tk} share {r['temporal'][tk]['share']:.3f} density {r['temporal'][tk]['density']:.2f}"
        if r["pitch_share"] is not None:
            line += f" | pitch {r['pitch_share']:.2f}"
        line += f" | agree IG-CAM {r['agreement']['ig_vs_gradcam_spectrum']:.2f} IG-occ {r['agreement']['ig_vs_occlusion_bands']:.2f}"
        print(line)


if __name__ == "__main__":
    main()
