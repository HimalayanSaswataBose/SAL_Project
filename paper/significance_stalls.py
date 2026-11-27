#!/usr/bin/env python3
"""Sensitivity of the paper's significance verdicts to the stalled-run replacements (the user, 2026-11-26: "Run 4").

The paper's tables replace each of the 15 stalled runs by a fresh seed (results_table.attempts). This reruns the
paper-scope tests (significance_paper.py: MelHuBERT left out) two other ways:
  kept     every stalled run stays in its seed slot and the replacements are ignored (the data as first run)
  dropped  the stalled runs and their replacements are both left out (those cells have 2 seeds)
and writes analysis/results/SIGNIFICANCE_PAPER_STALLS_{KEPT,DROPPED}.md, then compares every verdict with
SIGNIFICANCE_PAPER.md (the replacements, as reported).

    OMP_NUM_THREADS=1 ~/.venvs/sal/bin/python paper/significance_stalls.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "results"))
import results_table as rt  # noqa: E402
import significance as sig  # noqa: E402

rt.SHORT.pop("hubert_base_mel", None)  # the paper's scope
STALLED = set(rt.attempts())           # task/encoder/run of each stalled original


def collect_variant(mode):
    """results_table.collect without the replacement logic: seeds 0-2 only (replacements are seeds 3-5);
    mode 'dropped' also leaves the stalled originals out."""
    def collect(task_dir, task, want):
        out = defaultdict(lambda: defaultdict(lambda: {"vals": [], "utt": [], "pending": False, "old": None}))
        base = rt.RUNS / task_dir
        if not base.exists():
            return out
        entries = defaultdict(list)
        for enc in sorted(p for p in base.iterdir() if p.is_dir()):
            for d in sorted(p for p in enc.iterdir() if p.is_dir()):
                info = rt.parse(d.name)
                if info is None or not want(info) or info["seed"] >= 3:
                    continue
                rel = f"{task_dir}/{enc.name}/{d.name}"
                if mode == "dropped" and rel in STALLED:
                    continue
                res = d / "results.json"
                cell = out[(enc.name, info["cond"])][info["col"]]
                if not res.exists():
                    cell["pending"] = True
                    continue
                j = json.loads(res.read_text())
                v = rt.metric(task, j)
                if v is None:
                    continue
                if info["old"]:
                    cell["old"] = v
                else:
                    entries[((enc.name, info["cond"]), info["col"])].append(
                        (info["seed"], v, rt.metric(task, j, "test_utt")))
        for (key, col), es in entries.items():
            cell = out[key][col]
            es.sort(key=lambda e: e[0])
            cell["vals"] = [e[1] for e in es]
            cell["utt"] = [e[2] for e in es if e[2] is not None]
            cell["replaced"], cell["replaced0"] = 0, False
        return out
    return collect


def verdict_rows(text):
    """{(section, row label, column index): verdict symbol and margin} from the markdown tables."""
    rows, sec = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            sec = line[3:].strip()
        elif line.startswith("| ") and sec and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            n = next((k for k, c in enumerate(cells) if re.match(r"^\d+ / \d+", c) or re.match(r"^[▲▼=] ", c)),
                     len(cells))
            label = " | ".join(cells[:n])  # the row's names, without its seed counts
            for k, c in enumerate(cells):
                if re.match(r"^[▲▼=] ", c):
                    rows[(sec, label, k)] = c
    return rows


def main():
    ref_path = sig.OUT.with_name("SIGNIFICANCE_PAPER.md")
    ref = verdict_rows(ref_path.read_text())
    orig_collect = rt.collect
    summary = []
    for mode in ("kept", "dropped"):
        path = ref_path.with_name(f"SIGNIFICANCE_PAPER_STALLS_{mode.upper()}.md")
        if "--compare-only" not in sys.argv:
            rt.collect = collect_variant(mode)
            sig.OUT = path
            sig.main()
        new = verdict_rows(path.read_text())
        flips = [(k, ref[k], new.get(k)) for k in ref if (new.get(k) or "?")[0] != ref[k][0]]
        summary.append(f"## Stalled runs {mode}: {len(flips)} of {len(ref)} verdicts change")
        for (sec, label, col), a, b in flips:
            summary.append(f"- {sec} / {label} / column {col}: {a} -> {b}")
        summary.append("")
    rt.collect = orig_collect
    out = ref_path.with_name("SIGNIFICANCE_PAPER_STALLS.md")
    out.write_text("# Sensitivity of the paper's verdicts to the stalled-run replacements\n\n"
                   "Reference: SIGNIFICANCE_PAPER.md (stalled runs replaced by fresh seeds, as reported). "
                   f"{len(STALLED)} stalled runs; the paper's scope leaves MelHuBERT out.\n\n" + "\n".join(summary))
    print(out.read_text())


if __name__ == "__main__":
    main()
