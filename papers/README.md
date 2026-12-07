# Manuscript source

Both drafts of *Vary the Width, Round Once: Correctly Rounded FP64 Matrix Multiplication on GPUs* use the original two-column conference templates. Each directory includes the sections, bibliography and vector figures used by its manuscript.

| Manuscript | Build directory | Entry point |
| --- | --- | --- |
| ICML 2027 | [icml2027](icml2027) | [example_paper.tex](icml2027/example_paper.tex) |
| SC27 | [sc27/samples](sc27/samples) | [sigconf.tex](sc27/samples/sigconf.tex) |

## Build

Use a full TeX Live installation with pdfLaTeX and BibTeX. Run the following commands in the build directory. Set `paper=sigconf` for SC.

```sh
paper=example_paper
pdflatex -halt-on-error "$paper.tex"
bibtex "$paper"
pdflatex -halt-on-error "$paper.tex"
pdflatex -halt-on-error "$paper.tex"
pdflatex -halt-on-error "$paper.tex"
```

## Regenerate vector figures

For ICML, run the following from `icml2027/figures/analysis`. The six-device display uses the summary CSV shipped alongside its TikZ source.

```sh
pdflatex -halt-on-error -output-directory=.. ICML2027-Fig01-Local-Channel-Counts.tex
python3 draw_figures.py
python3 draw_shape_sensitivity.py
python3 draw_width_study.py
pdflatex -halt-on-error -output-directory=.. ICML2027-Fig05-Six-GPU-Selector-Transfer.tex
python3 draw_gp_workload.py
```

For SC, run the following from `sc27/samples/figures` with Matplotlib, NumPy, TeX Live and the Linux Libertine Type 1 fonts installed.

```sh
python3 make_figures.py
python3 make_shape_sensitivity.py
python3 make_external_baselines.py
pdflatex -halt-on-error SC27-Fig06-Six-GPU-Selector-Transfer-Single-Column.tex
python3 make_width_density.py
python3 make_gp_workload.py
```

The paired BCSSTK14 solve-time figure uses every timed round from the two A100 processes. From the repository root, run the following command to regenerate both venues' vector PDFs from the recorded wall times.

```sh
python3 runbooks/mixed-width/plot_holdout.py
```
