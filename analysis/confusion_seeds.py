"""The paper's phoneme error structure (RQ2) over seeds and both Conformers (the user, 2026-12-01: "Run 4"), CPU only.

Study A phoneme runs (given boundaries), base condition, seeds 0-2: seed 0's LoRA runs sit in
runs/pilot_frontends/phoneme, its head-only and full-rank runs and every seed-1/2 run in runs/phoneme. From each
run's test confusion matrix (results.json), as analysis/confusion.py:
  - share of errors keeping the true phone's manner, place (consonants) and voicing (consonants), and chance;
  - PanPhon feature distance of errors and its chance; feature error per token (PFER-like);
  - F1 per manner class and its share of the same seed's full-rank F1.
Mean and sd over seeds per Conformer and capacity; the seed-0 mean of the four training conditions (log-mel, as the
paper's Fig. 3 had it) is listed beside for reference.

    python -m analysis.confusion_seeds [--runs ~/SAL_Project/runs] [--out ~/SAL_Project/runs/ANALYSIS]
"""
import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

from analysis.confusion import error_structure, f1_per_class, feature_distance
from common.phonetics import MANNER, MANNERS, PHONES, PLACE, VOICELESS

ENCS = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch"}
CAPS = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
COND_SUFFIX = ["", "_mrec", "_vicreg", "_vicreg_mrec"]


def run_dir(runs, enc, cap, seed, suffix=""):
    name = f"{cap}_s{seed}{suffix}"
    for d in (runs / "phoneme" / enc / name, runs / "pilot_frontends" / "phoneme" / enc / name):
        if (d / "results.json").exists():
            return d
    return None


def measures(cm, same, dist, manner):
    f1, _ = f1_per_class(cm)
    out = {k: error_structure(cm, v) for k, v in same.items()}
    out["pfer"] = float((cm * dist).sum() / cm.sum())
    out["manner_f1"] = {m: float(f1[manner == m].mean()) for m in MANNERS}
    return out


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "sd": float(st.stdev(vals)) if len(vals) > 1 else 0.0, "n": len(vals)}


def fmt(c, d=2):
    if c is None:
        return "-"
    m = f"{c['mean']:.{d}f}".replace("0.", ".", 1) if c["mean"] < 1 else f"{c['mean']:.{d}f}"
    return f"{m} ± {c['sd']:.{d}f}".replace("± 0.", "± .") + (f" ({c['n']})" if c["n"] < 3 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path.home() / "SAL_Project" / "runs"))
    ap.add_argument("--out", default=str(Path.home() / "SAL_Project" / "runs" / "ANALYSIS"))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    dist = feature_distance()
    manner = np.array([MANNER[p] for p in PHONES])
    place = np.array([PLACE[p] or "" for p in PHONES])
    cons = manner != "vowel"
    voiced = np.array([p not in VOICELESS for p in PHONES])
    both_cons = np.where(cons[:, None] & cons[None, :], 1.0, np.nan)
    same = {"manner": (manner[:, None] == manner[None, :]).astype(float),
            "place": both_cons * (place[:, None] == place[None, :]),
            "voicing": both_cons * (voiced[:, None] == voiced[None, :]),
            "feature_distance": dist}
    cm_of = lambda d: np.asarray(json.loads((d / "results.json").read_text())["test"]["confusion"])

    per_seed, res, missing = {}, {}, []
    for enc in ENCS:
        for seed in (0, 1, 2):
            for cap in CAPS:
                d = run_dir(runs, enc, cap, seed)
                if d is None:
                    missing.append(f"{enc}/{cap}_s{seed}")
                    continue
                per_seed[(enc, seed, cap)] = measures(cm_of(d), same, dist, manner)
        for cap in CAPS:
            rows = [per_seed.get((enc, s, cap)) for s in (0, 1, 2)]
            rows = [r for r in rows if r]
            row = {"n": len(rows)}
            for k in ("manner", "place", "voicing", "feature_distance"):
                row[k] = {"observed": ms([r[k]["observed"] for r in rows]), "chance": ms([r[k]["chance"] for r in rows])}
            row["pfer"] = ms([r["pfer"] for r in rows])
            row["manner_f1"] = {m: ms([r["manner_f1"][m] for r in rows]) for m in MANNERS}
            share = {m: [] for m in MANNERS}
            for s in (0, 1, 2):
                r, f = per_seed.get((enc, s, cap)), per_seed.get((enc, s, "full"))
                if r and f:
                    for m in MANNERS:
                        share[m].append(r["manner_f1"][m] / f["manner_f1"][m])
            row["share_of_full_f1"] = {m: ms(v) for m, v in share.items()}
            res[f"{enc}|{cap}"] = row
        # the paper's former numbers: seed 0, mean of the four training conditions
        for cap in CAPS:
            rows = [measures(cm_of(d), same, dist, manner) for sfx in COND_SUFFIX
                    for d in [run_dir(runs, enc, cap, 0, sfx)] if d is not None]
            if cap == "head":  # head only has no auxiliary losses: one run
                rows = rows[:1]
            res[f"{enc}|{cap}|seed0_4cond"] = {
                k: {"observed": float(np.mean([r[k]["observed"] for r in rows])),
                    "chance": float(np.mean([r[k]["chance"] for r in rows]))}
                for k in ("manner", "place", "voicing", "feature_distance")} | {
                "pfer": float(np.mean([r["pfer"] for r in rows])), "n": len(rows)}
    res["_missing"] = missing
    out.mkdir(parents=True, exist_ok=True)
    (out / "CONFUSION_SEEDS.json").write_text(json.dumps(res, indent=1))

    md = ["# Phoneme error structure over seeds (Study A, base condition; mean ± sd over seeds 0-2)", "",
          "Share of errors keeping the true phone's manner, place (consonants) or voicing (consonants), observed / "
          "chance; PanPhon feature distance of errors, observed / chance; feature error per token (PFER). "
          "analysis/confusion_seeds.py.", ""]
    if missing:
        md += [f"Missing runs: {', '.join(missing)}", ""]
    for enc, name in ENCS.items():
        md += [f"## {name}", "", "| capacity | n | manner | place | voicing | feature distance | PFER |",
               "|---|---|---|---|---|---|---|"]
        for cap in CAPS:
            r = res[f"{enc}|{cap}"]
            cells = [f"{fmt(r[k]['observed'])} / {fmt(r[k]['chance'])}" for k in
                     ("manner", "place", "voicing", "feature_distance")]
            md.append(f"| {cap} | {r['n']} | " + " | ".join(cells) + f" | {fmt(r['pfer'], 3)} |")
        md += ["", "Seed 0, mean of the four training conditions (the former figure):", "",
               "| capacity | runs | manner | place | voicing | feature distance | PFER |", "|---|---|---|---|---|---|---|"]
        for cap in CAPS:
            r = res[f"{enc}|{cap}|seed0_4cond"]
            md.append(f"| {cap} | {r['n']} | " + " | ".join(
                f"{r[k]['observed']:.2f} / {r[k]['chance']:.2f}" for k in ("manner", "place", "voicing", "feature_distance"))
                + f" | {r['pfer']:.3f} |")
        md += ["", "Manner-class F1 as a share of the same seed's full-rank F1:", "",
               "| capacity | " + " | ".join(MANNERS) + " |", "|---" * (len(MANNERS) + 1) + "|"]
        for cap in CAPS[:-1]:
            r = res[f"{enc}|{cap}"]["share_of_full_f1"]
            md.append(f"| {cap} | " + " | ".join(fmt(r[m]) for m in MANNERS) + " |")
        md += ["", "Manner-class F1:", "", "| capacity | " + " | ".join(MANNERS) + " |", "|---" * (len(MANNERS) + 1) + "|"]
        for cap in CAPS:
            r = res[f"{enc}|{cap}"]["manner_f1"]
            md.append(f"| {cap} | " + " | ".join(fmt(r[m]) for m in MANNERS) + " |")
        md.append("")
    (out / "CONFUSION_SEEDS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
