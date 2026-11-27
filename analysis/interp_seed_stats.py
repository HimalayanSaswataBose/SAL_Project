"""Mean and sd over seeds of the paper's interpretability numbers (the user, 2026-11-26: "Run ... 5"), from the
outputs of analysis/results/interp_seeds.py (seed slots 0-2 as in the tables; a stalled run replaced by its
replacement, results_table.attempts; ViT-20ms r8/r32/r64 have no seed-0 checkpoint, so 2 seeds):

  knn10     10-NN accuracy of the test phone segments against the training segments, on the representation itself
            (analysis.protocol_tsne.knn_score; the corner numbers of the t-SNE figure);
  inside    share of the utterance's HiResCAM map inside the phone +-20 ms (mean over phonemes);
  enrich    cue-band enrichment of HiResCAM per phone group (analysis.ctc_act_report.enrichment);
  act       the same enrichment and inside share for the activation-only control (|A|) of the frozen front end,
            per seed (head only; full rank: the trained front end).

    python -m analysis.interp_seed_stats [--out ~/SAL_Project/runs/ANALYSIS]   # -> INTERP_SEEDS.md / .json (CPU)
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

from analysis.ctc_act_report import GROUPS, enrichment, inside
from analysis.protocol_tsne import knn_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "results"))
import results_table as rt  # noqa: E402

CAM = ["d1024_L4", "d1024_L4_patch", "vit_base_s2"]
ENCS = CAM + ["hubert_base", "tera_large_s2"]
NAME = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "vit_base_s2": "ViT-20ms",
        "hubert_base": "HuBERT", "tera_large_s2": "TERA-20ms"}
MODES = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]


def slot_runs(enc, mode):
    att = rt.attempts()
    names = []
    for seed in (0, 1, 2):
        name = f"{mode}_s{seed}_lr3e-4"
        reps = [r for r in att.get(f"phoneme_ctc/{enc}/{name}", [])
                if (rt.RUNS / "phoneme_ctc" / enc / r / "results.json").exists()]
        names.append(reps[-1] if reps else name)
    return names


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "sd": float(st.stdev(vals)) if len(vals) > 1 else 0.0, "n": len(vals),
            "vals": [float(v) for v in vals]}


def fmt(c, digits=2):
    if c is None:
        return "-"
    m = f"{c['mean']:.{digits}f}".lstrip("0") if c["mean"] < 1 else f"{c['mean']:.{digits}f}"
    return f"{m} ± {c['sd']:.{digits}f}".replace("± 0.", "± .") + (f" ({c['n']})" if c["n"] < 3 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "SAL_Project" / "runs" / "ANALYSIS"))
    a = ap.parse_args()
    out = Path(a.out)
    res = {}
    for enc in ENCS:
        for mode in MODES:
            runs = slot_runs(enc, mode)
            row = {"runs": runs}
            knn = []
            for run in runs:
                f = out / "tsne" / "phoneme_ctc" / f"{enc}__{run}.npz"
                if f.exists():
                    z = np.load(f)
                    knn.append(knn_score(z["train_x"], z["train_y"], z["test_x"], z["test_y"]))
            row["knn10"] = ms(knn)
            if enc in CAM:
                ins, enr = [], {g[0]: [] for g in GROUPS}
                ains, aenr = [], {g[0]: [] for g in GROUPS}
                heads = slot_runs(enc, "head")
                for slot, run in enumerate(runs):
                    f = out / "cam_avg" / enc / f"{run}.npz"
                    if f.exists():
                        z = np.load(f)
                        classes = [str(c) for c in z["classes"]]
                        ins.append(inside(z, "hires"))
                        for g, v in enrichment(z, "hires", classes).items():
                            enr[g].append(v)
                    # the activation-only control: below full rank the front end is the frozen one, i.e. the
                    # head-only run's of the same seed slot (a replacement seed has no head-only twin)
                    arun = run if mode == "full" else heads[slot]
                    f = out / "cam_avg_act" / enc / f"{arun}.npz"
                    if f.exists():
                        z = np.load(f)
                        classes = [str(c) for c in z["classes"]]
                        ains.append(inside(z, "anorm"))
                        for g, v in enrichment(z, "anorm", classes).items():
                            aenr[g].append(v)
                row["inside"] = ms(ins)
                row["enrich"] = {g: ms(v) for g, v in enr.items()}
                row["act_inside"] = ms(ains)
                row["act_enrich"] = {g: ms(v) for g, v in aenr.items()}
            res[f"{enc}|{mode}"] = row
    (out / "INTERP_SEEDS.json").write_text(json.dumps(res, indent=1))
    md = ["# Interpretability numbers over seeds (mean ± sd; (n) when fewer than 3 seeds)", "",
          "Seed slots 0-2 as in the results tables (stalled runs replaced); ViT-20ms r8/r32/r64: no seed-0 "
          "checkpoint. kNN: 10-NN accuracy of the representation; inside: share of the HiResCAM map inside the "
          "phone (+-20 ms); enrichment: cue-band share over all phones' (1 = none); activation: the frozen "
          "front end's |A| (the control).", "",
          "## 10-NN accuracy of the representation", "",
          "| model | " + " | ".join(MODES) + " |", "|---" * (len(MODES) + 1) + "|"]
    for enc in ENCS:
        md.append(f"| {NAME[enc]} | " + " | ".join(fmt(res[f'{enc}|{m}']['knn10']) for m in MODES) + " |")
    md += ["", "## HiResCAM: share inside the phone, and /s z/ and nasal enrichment", "",
           "| model | measure | " + " | ".join(MODES) + " |", "|---" * (len(MODES) + 2) + "|"]
    for enc in CAM:
        md.append(f"| {NAME[enc]} | inside | " + " | ".join(fmt(res[f'{enc}|{m}']['inside']) for m in MODES) + " |")
        for g in ("/s z/", "nasals", "/sh zh ch jh/", "front vowels", "back vowels"):
            md.append(f"| | {g} | " + " | ".join(fmt(res[f'{enc}|{m}']['enrich'][g]) for m in MODES) + " |")
        md.append(f"| | activation /s z/ | " + " | ".join(fmt(res[f'{enc}|{m}']['act_enrich']['/s z/']) for m in MODES) + " |")
        md.append(f"| | activation nasals | " + " | ".join(fmt(res[f'{enc}|{m}']['act_enrich']['nasals']) for m in MODES) + " |")
        md.append(f"| | activation inside | " + " | ".join(fmt(res[f'{enc}|{m}']['act_inside']) for m in MODES) + " |")
    (out / "INTERP_SEEDS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
