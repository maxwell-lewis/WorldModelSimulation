# Manuscript build

`python paper/build_paper.py` writes `main.tex` and compiles `main.pdf` with XeLaTeX
(TeX Gyre Termes, loaded by file name from TeX Live).

- `source/doc.xml`: block XML of the Claude Docs paper draft (the `xml` field of a full read of
  the doc's body node). Prose, tables, lists and captions are converted from it. To refresh,
  read the doc again and overwrite this file.
  A long read is capped (`complete: false` with a `next` pointer): read again with the payload
  `{"kind": "view", ...next}` (and again with its `then`, when the cut fell inside a list) and
  run `python paper/snapshot.py HEAD PART... TAIL`, which splices the saved replies and checks
  that they join. The cap moves when the text before it changes, so take the ids from the same
  round of reads. When a data figure is re-uploaded
  to the doc its blob id changes, so update the `MEDIA` map in `build_paper.py`.
- `sections/*.tex`: hand-written LaTeX for the math-heavy sections (2.1, 2.3, 2.4, 3.2,
  Appendix A), the nomenclature and Appendix C. The doc's text for those sections is not
  converted, so an edit there has to be made in both places. A line `%%LINES:path:a-b%%` in one
  of these files is replaced by those lines of a repository file, set verbatim; Appendix C takes
  the prompt, the system rules and the notes excerpts from their files this way.
- `figures/fig_*.pdf`: the three drawn diagrams, made by `draw_diagrams.py` in the same house
  style as the data figures. The doc shows the PNG versions of the same files, so after a change
  re-upload them to the doc and update the `MEDIA` map. Data figures
  come from `../results/figures/*.pdf` (`live/plot_live.py`). Their house style (three validated
  series colours with one marker each, TeX Gyre Heros labels, drawn at the 6.5 in text width)
  is set at the top of that script.

Appendices: a level-2 heading "Appendix X. Name" starts appendix X, and its tables and figures are
numbered X1, X2, ... (captions in the doc must say "Table B1.", "Figure B1."). Appendix A is
hand-written (`sections/appendix_a.tex`), as is Appendix C (`sections/appendix_c.tex`);
Appendices B and D are converted from the doc.

Left out of the manuscript: the draft note and the "Status against the submitted abstract"
table. Bracketed author notes are typeset in red; `\shownotesfalse` in the preamble hides them.

The class is plain `article` (11 pt, 1 in margins) because the venue is not fixed; swap the
`\documentclass` line and the title block in `build_paper.py` (`PREAMBLE`, `build`) for the
venue's template. Table and figure numbers are checked against the captions' own numbers at
build time, so the numbers typed in the prose stay right.
