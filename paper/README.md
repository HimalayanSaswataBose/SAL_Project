# Paper (ACL format)

`main.tex` is an anonymous ACL review submission: 8 pages of body text, plus Limitations, the Ethics
statement and the references. The author block is commented out at the top of the file.

## Build

`acl.sty` and `acl_natbib.bst` are the official files from <https://github.com/acl-org/acl-style-files>.
`main.pdf` is the compiled paper: 12 pages, body on pages 1-8 (all figures in the main text, no appendix), then
Limitations, Ethics and references.

- With TeX Live: `pdflatex main && bibtex main && pdflatex main && pdflatex main`
- With Tectonic, the way `main.pdf` was built on the cluster (no TeX Live there):
  `conda create -p <env> -c conda-forge tectonic`, then `tectonic -X compile main.tex`
- On Overleaf: upload this folder (`main.tex`, `references.bib`, `acl.sty`, `acl_natbib.bst`, `generated/`).
It needs TikZ/PGFPlots (`groupplots` library), `booktabs`, `amssymb`, `inconsolata` and `microtype`.

## Figures and result tables

Every plot is drawn by PGFPlots/TikZ from data in `generated/`, which `make_figures.py` writes from the
project's final reports. No number in a figure or result table is typed by hand.

```
python3 make_figures.py                                       # stdlib only
~/.venvs/sal/bin/python make_figures.py --profiles            # also fig_cues, fig_tsne, fig_cam_{lm,pa,vit} (reads .npz, needs numpy)
```

| file | source |
|---|---|
| `generated/fig_studya.tex` | `RESULTS_BY_TASK.md`, Phase 1 sections (Study A) |
| `generated/fig_errors.tex` | `PROJECT_REPORT.md` §5.5 (fixed numbers) |
| `generated/fig_protocol.tex` | `RESULTS_BY_TASK.md`, parameter-matched comparison (Study B; MelHuBERT left out) |
| `generated/tab_planned.tex`, `generated/tab_h2h.tex` | `SIGNIFICANCE_PAPER.md` (`significance_paper.py`: the pre-specified tests without MelHuBERT, which this paper leaves out) |
| `generated/fig_cues.tex` | `ANALYSIS/cam_avg/d1024_L4`, `ANALYSIS/cam_avg_act/d1024_L4`, `ANALYSIS/ACT_CONTROL.json` |
| `generated/fig_tsne.tex` (t-SNE grid), `generated/fig_cam_{lm,pa,vit}.tex` (one map figure per model: Grad-CAM at full rank, HiResCAM at every configuration) | `ANALYSIS/tsne/phoneme_ctc_maps.npz` (from `python -m analysis.tsne_maps`), `ANALYSIS/tsne/scores.json`, `ANALYSIS/cam_avg{,_act}` |

The t-SNE scatters and the heat maps are drawn natively (marks; quantised rectangles) and kept small enough for
TeX's main memory.

The reports live in `~/SAL_Project/runs` (`--runs` to change it). Rerun the script whenever the reports are
regenerated.
