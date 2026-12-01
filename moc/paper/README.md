# Manuscript build

The manuscript is the short version (14 pages in the AIAA class, abstract under 200 words).
`extended.pdf` is the 35-page version it was cut from, with per-start tables, the prompt and
notes excerpts, the Guard-in-front and free-flight tests, and the full list of limitations; its
doc snapshot and sections are in git at commit 6cf208b.

`python paper/build_paper.py` writes `main.tex` and compiles `main.pdf` in the AIAA conference
template: `pdflatex`, `bibtex`, `pdflatex` twice, with `new-aiaa.cls` and `new-aiaa.bst` (the
Overleaf AIAA template, v1.2, copied here unchanged).

- Overleaf: `python paper/build_paper.py --overleaf` writes `overleaf.zip`, a self-contained
  project (main.tex with the class's own fonts, figures, class, bibliography style, refs.bib).
  Edits made on Overleaf are not carried back to the doc.
- Fonts: the class loads `newtxtext` and `newtxmath`, which need `binhex.tex` from TeX Live's
  plain-generic collection (`texlive-plaingeneric` on Arch). When that file is missing the build
  says so and sets the same Times design with TeX Gyre Termes and `mathptmx` instead. Install the
  collection before producing the PDF that is submitted.
- What the build does for the template: section references are rewritten to the template's
  numbering ("Section 6.5" in the doc becomes "Sec. VII.E", since the Nomenclature is Section I),
  "Figure" becomes "Fig." except at the start of a sentence, headings are set in title case, the
  abstract is joined into one paragraph, the appendices are unnumbered sections placed before the
  acknowledgments, and the references come from `refs.bib` in order of citation. The doc keeps
  its own Arabic numbering and its own reference list; key `rN` in `refs.bib` is entry N there,
  so a change to a reference has to be made in both places.
- Still to be supplied by the authors: the first-page footnotes with each author's job title,
  department and AIAA member grade, and the zip code in the affiliation line.
- `source/doc.xml`: block XML of the Claude Docs paper draft (the `xml` field of a full read of
  the doc's body node). Prose, tables, lists and captions are converted from it. To refresh,
  read the doc again and overwrite this file.
  A long read is capped (`complete: false` with a `next` pointer): read again with the payload
  `{"kind": "view", ...next}` (and again with its `then`, when the cut fell inside a list) and
  run `python paper/snapshot.py HEAD PART... TAIL`, which splices the saved replies and checks
  that they join. The cap moves when the text before it changes, so take the ids from the same
  round of reads. When a data figure is re-uploaded
  to the doc its blob id changes, so update the `MEDIA` map in `build_paper.py`.
- `sections/*.tex`: hand-written LaTeX for the math-heavy sections (2.1, 2.3, 2.4, the
  Appendix) and the nomenclature. The doc's text for those sections is not converted, so an
  edit there has to be made in both places. A line `%%LINES:path:a-b%%` in one of these files
  is replaced by those lines of a repository file, set verbatim (used by the extended version).
- `figures/fig_*.pdf`: the three drawn diagrams, made by `draw_diagrams.py` in the same house
  style as the data figures. The doc shows the PNG versions of the same files, so after a change
  re-upload them to the doc and update the `MEDIA` map. Data figures
  come from `../results/figures/*.pdf` (`live/plot_live.py`). Their house style (three validated
  series colours with one marker each, TeX Gyre Heros labels, drawn at the 6.5 in text width)
  is set at the top of that script.

Appendices: a level-2 heading "Appendix X. Name" starts appendix X, and its tables and figures are
numbered X1, X2, ... A single appendix is headed "Appendix". The one here is hand-written
(`sections/appendix_a.tex`).

Left out of the manuscript: the draft note and the "Status against the submitted abstract"
table. Bracketed author notes are typeset in red; `\shownotesfalse` in the preamble hides them.

Table and figure numbers are checked against the captions' own numbers at
build time, so the numbers typed in the prose stay right.
