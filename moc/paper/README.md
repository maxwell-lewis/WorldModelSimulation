# Manuscript build

`python paper/build_paper.py` writes `main.tex` and compiles `main.pdf` with XeLaTeX
(TeX Gyre Termes, loaded by file name from TeX Live).

- `source/doc.xml`: block XML of the Claude Docs paper draft (the `xml` field of a full read of
  the doc's body node). Prose, tables, lists and captions are converted from it. To refresh,
  read the doc again and overwrite this file.
  A long read is capped (`complete: false` with a `next` pointer): read again from the
  block it names and splice the tail in before building. When a data figure is re-uploaded
  to the doc its blob id changes, so update the `MEDIA` map in `build_paper.py`.
- `sections/*.tex`: hand-written LaTeX for the math-heavy sections (2.1, 2.3, 2.4, 3.2,
  Appendix A). The doc's text for those sections is not converted, so an edit there has to
  be made in both places.
- `figures/fig_*.pdf`: the three drawn diagrams, made by `draw_diagrams.py` in the same house
  style as the data figures. The doc shows the same diagrams as widgets, which keep the doc's
  own theme colours (widgets may only use theme tokens); a change to one has to be made in both. Data figures
  come from `../results/figures/*.pdf` (`live/plot_live.py`). Their house style (three validated
  series colours with one marker each, TeX Gyre Heros labels, drawn at the 6.5 in text width)
  is set at the top of that script.

Left out of the manuscript: the draft note and the "Status against the submitted abstract"
table. Bracketed author notes are typeset in red; `\shownotesfalse` in the preamble hides them.

The class is plain `article` (11 pt, 1 in margins) because the venue is not fixed; swap the
`\documentclass` line and the title block in `build_paper.py` (`PREAMBLE`, `build`) for the
venue's template. Table and figure numbers are checked against the captions' own numbers at
build time, so the numbers typed in the prose stay right.
