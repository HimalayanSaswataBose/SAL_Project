#!/usr/bin/env python3
"""significance.py for the ACL paper's scope (the user, 2026-11-25: "in this paper - ignore MelHuBERT. We include it
in another greater submission"): the same pre-specified tests, with MelHuBERT left out of the baselines, so each
Holm family is 3 baselines x 3 comparisons = 9 tests per task row and Conformer (per rank: 3 x 6 = 18).
Removing hypotheses from a Holm family can only keep or add rejections, never remove them.

    OMP_NUM_THREADS=1 ~/.venvs/sal/bin/python paper/significance_paper.py
    # -> analysis/results/SIGNIFICANCE_PAPER.md; copy it to ~/SAL_Project/runs/ for make_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "results"))
import results_table as rt  # noqa: E402
import significance as sig  # noqa: E402

rt.SHORT.pop("hubert_base_mel", None)
sig.OUT = sig.OUT.with_name("SIGNIFICANCE_PAPER.md")


def main():
    sig.main()
    text = sig.OUT.read_text()
    for a, b in [("(12 tests: 4 baselines x 3 comparisons; before, 24 over both front ends)",
                  "(9 tests: 3 baselines x 3 comparisons; MelHuBERT left out for the paper)"),
                 ("(4 baselines x 6 ranks = 24)", "(3 baselines x 6 ranks = 18)")]:
        text = text.replace(a, b)
    sig.OUT.write_text("# Paper scope: MelHuBERT left out (significance_paper.py)\n\n" + text)


if __name__ == "__main__":
    main()
