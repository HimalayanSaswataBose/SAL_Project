#!/usr/bin/env python3
"""The paper-scope tests (significance_paper.py: MelHuBERT left out) with each 2026-12-01 follow-up swapped in (the
user: "Run 4 and 5, then 2, 1, 3, 8"). Same plan, families and Holm correction as the paper; only the data change:

  nopitch  emotion: both Conformers without pitch channels (runs/emotion_random_nopitch), every capacity
  batch    the Conformers' full rank at the baselines' batch (runs/phoneme_ctc_bm: 160 s as TERA and ViT;
           runs/kws_bm: 128 s as every baseline), in place of their 240 s full-rank cells
  linhead  speaker ID: both Conformers with the baselines' head (mean pooling, linear layer, cross-entropy;
           runs/speaker_cpc_linhead), every capacity
  ties     seeds 3-4 added on both sides of the cells tied with TERA-20ms (runs/kws_extra: r16, r64-r256, both
           Conformers; runs/speaker_cpc_extra: r256, log-mel). A follow-up beside the 3-seed verdicts, not a
           replacement: seeds added only where a test tied favour rejection (optional stopping)
  all      nopitch + batch + linhead together (every protocol asymmetry the follow-ups remove)

A swapped-in cell without results yet is left empty (its tests read "needs >=2 seeds"), never filled from the
original runs. Writes analysis/results/SIGNIFICANCE_FU_<name>.md per follow-up and analysis/results/FOLLOWUPS.md:
progress, stalled runs (the paper's rule, measured against the cell's best seed), every verdict that differs from
SIGNIFICANCE_PAPER.md, and the swapped cells' means next to the originals.

    OMP_NUM_THREADS=1 ~/.venvs/sal/bin/python paper/significance_followups.py     # copy FOLLOWUPS.md to ~/SAL_Project/runs
"""
import copy
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "results"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import results_table as rt  # noqa: E402
import significance as sig  # noqa: E402
from significance_stalls import verdict_rows  # noqa: E402

rt.SHORT.pop("hubert_base_mel", None)  # the paper's scope
CONF, TERA = list(rt.FRONT), "tera_large_s2"
TIE_RANKS = ["r16", "r64", "r128", "r256"]
# follow-up -> {original run group: (follow-up run group, encoders, columns (None: all), "replace" | "add")}
FU = {
    "nopitch": {"emotion_random": ("emotion_random_nopitch", CONF, None, "replace")},
    "batch": {"phoneme_ctc": ("phoneme_ctc_bm", CONF, ["full"], "replace"), "kws": ("kws_bm", CONF, ["full"], "replace")},
    "linhead": {"speaker_cpc": ("speaker_cpc_linhead", CONF, None, "replace")},
    "ties": {"kws": ("kws_extra", CONF + [TERA], TIE_RANKS, "add"),
             "speaker_cpc": ("speaker_cpc_extra", ["d1024_L4", TERA], ["r256"], "add")},
}
FU["all"] = {**FU["nopitch"], **FU["batch"], **FU["linhead"]}
EXPECTED = {"emotion_random_nopitch": 48, "phoneme_ctc_bm": 6, "kws_bm": 6, "speaker_cpc_linhead": 48, "kws_extra": 24,
            "speaker_cpc_extra": 4}
LABEL = {"nopitch": "2. Emotion without pitch", "batch": "1. Full rank at the baselines' batch",
         "linhead": "3. Speaker ID with the baselines' linear head", "ties": "8. Seeds 3-4 for the TERA-20ms ties",
         "all": "2 + 1 + 3 together"}
ORIG = rt.collect
PER_RANK = "Per rank (amendment 2026-11-23: each LoRA rank on its own)"


def patched(spec):
    def collect(task_dir, task, want):
        out = ORIG(task_dir, task, want)
        if task_dir not in spec:
            return out
        group, encs, cols, how = spec[task_dir]
        fu = ORIG(group, task, want)
        for enc in encs:
            src = fu.get((enc, "base"), {})
            for col in cols or rt.COLS:
                c = src.get(col)
                dst = out[(enc, "base")][col]
                vals, utt = (list(c["vals"]), list(c["utt"])) if c else ([], [])
                if how == "add":
                    dst["vals"], dst["utt"] = dst["vals"] + vals, dst["utt"] + utt
                else:
                    out[(enc, "base")][col] = {"vals": vals, "utt": utt, "pending": bool(c and c["pending"]),
                                               "old": None, "replaced": 0, "replaced0": False}
        return out
    return collect


def totals(text, row):
    """The bold total row of a significance report, as 'log-mel / patch'."""
    line = next((x for x in text.splitlines() if x.startswith(f"| {row} |")), None)
    return " / ".join(c.strip().strip("*") for c in line.strip().strip("|").split("|")[1:]) if line else "?"


def runs_in(group):
    base = rt.RUNS / group
    found = [d for d in base.glob("*/*") if d.is_dir() and rt.parse(d.name)] if base.exists() else []
    return found, [d for d in found if (d / "results.json").exists()]


def stalls(group, task):
    """Finished runs of the group that the paper's rule calls stalled against their cell's best seed."""
    _, done = runs_in(group)
    cells = {}
    for d in done:
        s = rt.run_stats(task, d)
        if s and s[0] is not None:
            cells.setdefault((d.parent.name, rt.SEED.sub("_sX", d.name, count=1)), []).append((d, s))
    out = []
    for runs in cells.values():
        ok = [s for _, s in runs if s[1] is not None]
        if len(ok) < 2:
            continue
        ref = (min if task in rt.LOWER else max)(ok, key=lambda s: s[0])
        out += [f"{d.parent.parent.name}/{d.parent.name}/{d.name} ({s[0]:.3f}, train loss {s[1]:.2f} vs {ref[1]:.2f})"
                for d, s in runs if s is not ref and s[1] is not None and rt.is_stalled(task, s, ref)]
    return out


def means(task, spec_task, utt=False):
    """Rows: encoder, column, original mean (n), follow-up mean (n) for the swapped cells."""
    group, encs, cols, how = spec_task
    orig = ORIG(task, task, lambda i: i["lr3"])
    fu = ORIG(group, task, lambda i: i["lr3"])
    rows = []
    for enc in encs:
        for col in cols or rt.COLS:
            a = (orig.get((enc, "base"), {}).get(col) or {}).get("utt" if utt else "vals", [])
            b = (fu.get((enc, "base"), {}).get(col) or {}).get("utt" if utt else "vals", [])
            if how == "add":
                b = a + b
            f = lambda v: f"{np.mean(v):.3f} ({len(v)})" if v else "-"
            rows.append(f"| {task}{' (utt.)' if utt else ''} | {rt.SHORT.get(enc) or rt.FRONT.get(enc)} | {col} | {f(a)} | {f(b)} |")
    return rows


def main():
    res_dir = sig.OUT.parent
    ref = verdict_rows(res_dir.joinpath("SIGNIFICANCE_PAPER.md").read_text())
    md = ["# Follow-ups to the parameter-matched comparison (2026-12-01)", "",
          "The paper's tests (SIGNIFICANCE_PAPER.md: same plan, families and Holm correction) with each follow-up's runs "
          "swapped in. paper/significance_followups.py. Each follow-up's full report: SIGNIFICANCE_FU_<name>.md.", ""]
    md += ["## Progress", "", "| run group | finished / expected | stalled (paper's rule) |", "|---|---|---|"]
    for group, n in EXPECTED.items():
        found, done = runs_in(group)
        task = group.split("_nopitch")[0].split("_bm")[0].split("_linhead")[0].split("_extra")[0]
        st = stalls(group, task)
        md.append(f"| {group} | {len(done)} / {n} | {'; '.join(st) if st else 'none'} |")
    md.append("")
    for name, spec in FU.items():
        rt.collect = patched(spec)
        sig.OUT = res_dir / f"SIGNIFICANCE_FU_{name}.md"
        with redirect_stdout(io.StringIO()):
            sig.main()
        rt.collect = ORIG
        text = sig.OUT.read_text()
        new = verdict_rows(text)
        tally = lambda v: " · ▼ " in v  # the count rows (wins and losses per model, per rank totals)
        changed = [(k, ref[k], new.get(k)) for k in ref if not tally(ref[k]) and (new.get(k) or "?") != ref[k]]
        flips = [(k, a, b) for k, a, b in changed if (b or "?")[0] != a[0]]
        tasks_touched = {t for t in spec}
        md += [f"## {LABEL[name]}", "",
               f"Verdicts that change kind (▲ / = / ▼ / pending): {len(flips)} of "
               f"{sum(not tally(v) for v in ref.values())}; margins that move: {len(changed) - len(flips)}. Totals with "
               "the follow-up (log-mel / patch): planned "
               + totals(text, "**all tasks**") + "; per rank " + totals(text, "**all ranks**") + ".", ""]
        for (sec, label, col), a, b in flips:
            md.append(f"- {sec} / {label} / column {col}: {a} → {b or 'missing'}")
        if flips:
            md.append("")
        if name != "all":
            md += ["| task | model | column | original mean (seeds) | follow-up mean (seeds) |", "|---|---|---|---|---|"]
            for t in sorted(tasks_touched):
                md += means(t, spec[t])
                if t == "speaker_cpc":
                    md += means(t, spec[t], utt=True)
            md.append("")
    out = res_dir / "FOLLOWUPS.md"
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
