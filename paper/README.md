# Paper (ACL format)

`main.tex` is an anonymous ACL review submission: 8 pages of body text, plus Limitations, the Ethics
statement and the references. The author block is commented out at the top of the file.

## Build

1. Put `acl.sty` and `acl_natbib.bst` from <https://github.com/acl-org/acl-style-files> (the `latex/`
   folder) next to `main.tex`. On Overleaf, start from the official ACL template and upload
   `main.tex`, `references.bib` and `generated/`.
2. Compile:
   ```
   pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```
   It needs TikZ/PGFPlots (`pgfplots` with the `groupplots` library), `booktabs`, `amssymb`, `inconsolata`
   and `microtype`, all of which are in a standard TeX Live.

## Figures and result tables

Every plot is drawn by PGFPlots/TikZ from data in `generated/`, which `make_figures.py` writes from the
project's final reports. No number in a figure or result table is typed by hand.

```
python3 make_figures.py                                       # stdlib only
~/.venvs/sal/bin/python make_figures.py --profiles            # also fig_profiles.tex (reads .npz, needs numpy)
```

| file | source |
|---|---|
| `generated/fig_studya.tex` | `RESULTS_BY_TASK.md`, Phase 1 sections (Study A) |
| `generated/fig_errors.tex` | `PROJECT_REPORT.md` §5.5 (fixed numbers) |
| `generated/fig_protocol.tex` | `RESULTS_BY_TASK.md`, parameter-matched comparison (Study B) |
| `generated/tab_planned.tex`, `generated/tab_h2h.tex` | `SIGNIFICANCE.md` |
| `generated/fig_act.tex` | `ANALYSIS/ACT_CONTROL.json` |
| `generated/fig_profiles.tex` | `ANALYSIS/cam_avg/d1024_L4`, `ANALYSIS/cam_avg_act/d1024_L4` |

The reports live in `~/SAL_Project/runs` (`--runs` to change it). Rerun the script whenever the reports are
regenerated.
