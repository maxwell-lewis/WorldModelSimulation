#!/usr/bin/env python
"""Build the manuscript (paper/main.tex -> paper/main.pdf) from the paper draft.

Sources:
  paper/source/doc.xml   block XML of the Claude Docs paper draft (the `xml` of a full
                         `read` of the doc's body node); prose, tables, lists, captions.
  paper/sections/*.tex   hand-written LaTeX for the math-heavy sections (OVERRIDES); the
                         doc's own text for those sections is not converted.
  paper/figures/fig_*    the three drawn diagrams (draw_diagrams.py; PDF here, PNG in the doc).
  results/figures/*.pdf  the data figures (live/plot_live.py).

The working table "Status against the submitted abstract" and the draft note are left out.
Bracketed author notes become \\authornote{...}; set \\shownotesfalse in main.tex to hide them.

Run: python paper/build_paper.py [--no-pdf]      (pdflatex and bibtex)
     python paper/build_paper.py --overleaf      (writes overleaf.zip, a self-contained project)
"""
from __future__ import annotations

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TITLE_NOTE = "Submitted abstract title: Retrieving Intelligence as Mixture-of-Claws in Close-Proximity Operation Environments"
AUTHORS = ["Maxwell Lewis", "Di Wu"]
AFFILIATION = "XDLabs, Embry-Riddle Aeronautical University, Daytona Beach, Florida, USA"

# Heading prefix -> hand-written section body.
OVERRIDES = {"2.1 ": "2_1.tex", "2.3 ": "2_3.tex", "2.4 ": "2_4.tex",
             "Appendix A": "appendix_a.tex", "Nomenclature": "nomenclature.tex"}
# %%LINES:path:a-b%% in a hand-written section: those lines of a repository file, verbatim.
LINES = re.compile(r"%%LINES:([^:%]+):(\d+)-(\d+)%%")


def verbatim_lines(m: re.Match) -> str:
    lines = (HERE / m.group(1)).read_text().split("\n")[int(m.group(2)) - 1:int(m.group(3))]
    assert lines and all(ord(c) < 128 for ln in lines for c in ln), m.group(0)
    return ("\\begin{Verbatim}[breaklines,breakanywhere=false,fontsize=\\scriptsize,frame=leftline,"
            "framesep=2mm,xleftmargin=3mm]\n" + "\n".join(lines) + "\n\\end{Verbatim}")
# Doc picture -> file, relative to paper/.
MEDIA = {"blob/68206fec-e4bb": ("../results/figures/live_hindsight.pdf", 0.9),
         "blob/10153969-e6c1": ("../results/figures/live_lawchange.pdf", 0.7),
         "blob/2a09379d-c262": ("../results/figures/live_forced.pdf", 1.0),
         "blob/937e08cb-9d4c": ("../results/figures/live_paths.pdf", 0.85),
         "blob/5e386522-97a4": ("../results/figures/live_freeflight.pdf", 1.0),
         "blob/b41a0870-d01a": ("figures/fig_geometry.pdf", 1.0),
         "blob/0d20245d-0b42": ("figures/fig_system.pdf", 0.8),
         "blob/95ac743e-463c": ("figures/fig_notes.pdf", 1.0)}

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
UNI = {"Δ": r"\ensuremath{\Delta}", "→": r"\ensuremath{\rightarrow}", "²": r"\textsuperscript{2}", "α": r"\ensuremath{\alpha}", "γ": r"\ensuremath{\gamma}",
       "ρ": r"\ensuremath{\rho}", "ν": r"\ensuremath{\nu}", "ε": r"\ensuremath{\varepsilon}",
       "π": r"\ensuremath{\pi}", "Φ": r"\ensuremath{\Phi}", "Γ": r"\ensuremath{\Gamma}",
       "ᵀ": r"\ensuremath{^{\top}}", "⁻": r"\ensuremath{^{-}}", "¹": r"\textsuperscript{1}",
       "⁺": r"\ensuremath{^{+}}", "⁰": r"\textsuperscript{0}", "≻": r"\ensuremath{\succ}",
       "≺": r"\ensuremath{\prec}", "≽": r"\ensuremath{\succeq}", "≼": r"\ensuremath{\preceq}",
       "↦": r"\ensuremath{\mapsto}", "√": r"\ensuremath{\surd}", "‖": r"\ensuremath{\Vert}",
       "⋆": r"\ensuremath{^{\star}}", "∎": r"\ensuremath{\blacksquare}", "·": r"\textperiodcentered{}",
       "ḣ": r"\ensuremath{\dot h}"}
TOKEN = re.compile(r"\[(\d{1,2}(?:, ?\d{1,2})*)\]"                                  # citation
                   r"|(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![A-Za-z0-9_])"  # identifier
                   r'|"([^"]*)"')                                                   # quoted words
seen_tokens: dict[str, str] = {}


def esc(s: str) -> str:
    return "".join(SPECIAL.get(c, UNI.get(c, c)) for c in s)


def conv(s: str | None) -> str:
    """Plain doc text -> LaTeX."""
    if not s:
        return ""
    out, pos = [], 0
    for m in TOKEN.finditer(s):
        out.append(esc(s[pos:m.start()]))
        pos = m.end()
        if m.group(1):
            out.append("~\\cite{" + ",".join(f"r{k.strip()}" for k in m.group(1).split(",")) + "}")
            if out[-2].endswith(" "):
                out[-2] = out[-2][:-1]
        elif m.group(2):
            tok = m.group(2)
            base, *subs = tok.split("_")
            if len(base) == 1:      # x_B, K_G, t_go: a symbol
                sub = ",".join(subs)
                sub = sub if len(sub) == 1 or sub.isdigit() else rf"\mathrm{{{sub}}}"
                tex = rf"\ensuremath{{{base}_{{{sub}}}}}"
            else:                   # guard_fit, lqdg_hybrid: a name
                tex = r"\code{" + tok.replace("_", r"\_") + "}"
            seen_tokens[tok] = tex
            out.append(tex)
        else:
            out.append("``" + conv(m.group(3)) + "''")
    out.append(esc(s[pos:]))
    return "".join(out)


WRAP = {"bold": r"\textbf{%s}", "italic": r"\emph{%s}", "code": r"\code{%s}"}


def inline(e: ET.Element) -> str:
    out = conv(e.text) if e.tag != "code" else esc(e.text or "")
    for c in e:
        if c.tag in WRAP:
            out += WRAP[c.tag] % inline(c)
        elif c.tag in ("text",):
            out += inline(c)
        out += conv(c.tail)
    return out


def plain(e: ET.Element) -> str:
    return "".join(e.itertext())


def para(e: ET.Element) -> str:
    return "".join(inline(c) for c in e if c.tag == "text").strip()


def lead_in(e: ET.Element) -> str:
    """A paragraph that opens with bold words ending in a full stop becomes \\paragraph{}."""
    texts = [c for c in e if c.tag == "text"]
    if texts and len(texts[0]) == 1 and texts[0][0].tag == "bold" and not (texts[0].text or "").strip():
        head = inline(texts[0][0]).strip()
        rest = (conv(texts[0][0].tail) + "".join(inline(c) for c in texts[1:])).strip()
        if head.endswith("."):
            return rf"\paragraph{{{head}}} {rest}"
    return para(e)


def table_tex(t: ET.Element, caption: str, label: str) -> str:
    rows = [[" ".join(para(p) for p in cell if p.tag == "paragraph") for cell in row] for row in t]
    rows = [[c.replace(r" \ensuremath{\rightarrow}", r"\newline\ensuremath{\rightarrow}") for c in r] for r in rows]
    nc = max(len(r) for r in rows)
    size = r"\small" if nc <= 4 else (r"\footnotesize" if nc <= 6 else r"\scriptsize")
    first = 1.5 if nc >= 5 else 1.0
    rest = (nc - first) / (nc - 1) if nc > 1 else 1.0
    col = r">{\raggedright\arraybackslash\hsize=%.3f\hsize}X"
    spec = "@{}" + col % first + (col % rest) * (nc - 1) + "@{}"
    body = [" & ".join(rf"\textbf{{{c}}}" for c in rows[0]) + r" \\", r"\midrule"]
    body += [" & ".join(r + [""] * (nc - len(r))) + r" \\" for r in rows[1:]]
    return "\n".join([r"\begin{table}[!htb]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}",
                      rf"\caption{{{caption}}}\label{{{label}}}",
                      rf"\begin{{tabularx}}{{\textwidth}}{{{spec}}}", r"\toprule", *body,
                      r"\bottomrule", r"\end{tabularx}", r"\end{table}"])


def figure_tex(key: str, caption: str) -> str:
    path, width = MEDIA[key]
    return "\n".join([r"\begin{figure}[!htb]", r"\centering",
                      rf"\includegraphics[width={width}\textwidth]{{{path}}}",
                      rf"\caption{{{caption}}}", r"\end{figure}"])


def list_tex(lst: ET.Element) -> list[str]:
    return [r"\item " + " ".join(lead_in(p) if p.tag == "paragraph" else "" for p in item) for item in lst]


CAP = re.compile(r"^(Table|Figure) ([A-Z]?\d+)\. ")
APP_LABEL = {"A": "app:riccati", "B": "app:freeflight", "C": "app:prompts", "D": "app:perstart"}
PREAMBLE = r"""% Generated by paper/build_paper.py from paper/source/doc.xml, paper/sections/*.tex and
% paper/refs.bib. Edit those, not this file. Class: the AIAA conference template (new-aiaa).
\documentclass[conf]{new-aiaa}
\let\openbox\relax   % newtxmath defines it, and amsthm, loaded after the class, defines it again
\usepackage{amsmath,amsthm,mathtools}
\usepackage{graphicx,booktabs,tabularx,array,float,xcolor,longtable}
\setlength\LTleft{0pt}
\hypersetup{hidelinks}
\usepackage{xurl}
\usepackage{placeins}
\usepackage{fvextra}
% Floats stay inside their section.
\let\oldsection\section \renewcommand{\section}{\FloatBarrier\oldsection}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.8}
\setcounter{topnumber}{4}\setcounter{bottomnumber}{3}\setcounter{totalnumber}{6}
\newtheorem{proposition}{Proposition}
\newcommand{\T}{^{\top}}
\newcommand{\Bt}{\tilde B}
\newcommand{\Rt}{\tilde R}
\newcommand{\Req}{R_{\mathrm{eq}}}
\newcommand{\Keq}{K_{\mathrm{eq}}}
\newcommand{\Acl}{A_{\mathrm{cl}}}
\newcommand{\code}[1]{\texttt{#1}}
\DeclareMathOperator{\In}{In}
\DeclareMathOperator{\diag}{diag}
\DeclareMathOperator{\blkdiag}{blkdiag}
\DeclareMathOperator{\clip}{clip}
\newif\ifshownotes \shownotestrue   % \shownotesfalse hides the author notes
\newcommand{\authornote}[1]{\ifshownotes\par\smallskip\noindent{\color{red!65!black}\small[Author note: #1]}\par\smallskip\fi}
"""


def merge_runs(root: ET.Element) -> None:
    """Join neighbouring text runs of the same kind. The doc stores an edited paragraph as many
    short runs, which would split identifiers, citations and bold lead-ins across elements."""
    def kind(t: ET.Element) -> str:
        return t[0].tag if len(t) == 1 else ""

    for parent in root.iter():
        runs = [c for c in parent if c.tag == "text"]
        if len(runs) < 2 or any(len(t) > 1 for t in runs):
            continue
        kids = list(parent)
        for prev, cur in zip(kids, kids[1:]):
            if prev.tag == cur.tag == "text" and kind(prev) == kind(cur) and not (cur.tail or "").strip():
                keep = cur[0] if len(cur) else cur
                src = prev[0] if len(prev) else prev
                keep.text = (src.text or "") + (keep.text or "")
                parent.remove(prev)


def build(class_fonts: bool = False) -> str:
    root = ET.fromstring((HERE / "source" / "doc.xml").read_text())
    merge_runs(root)
    blocks = list(root)

    # Captions: the paragraph right after a table or picture.
    cap_of: dict[int, tuple[str, str, str]] = {}
    for i, b in enumerate(blocks[:-1]):
        is_pic = b.tag == "embed" or (b.tag == "paragraph" and b.find("media") is not None)
        if b.tag == "table" or is_pic:
            nxt = blocks[i + 1]
            m = CAP.match(plain(nxt)) if nxt.tag == "paragraph" else None
            if m:
                cap_of[i] = (m.group(1), m.group(2), CAP.sub("", para(nxt), count=0))
    # para() output is LaTeX; strip the "Table N. " prefix there too.
    cap_of = {i: (k, n, re.sub(r"^(Table|Figure) [A-Z]?\d+\. ", "", c)) for i, (k, n, c) in cap_of.items()}
    tables = {n: table_tex(blocks[i], c, f"tab:{n}") for i, (k, n, c) in cap_of.items() if k == "Table"}

    out: list[str] = []
    title, abstract, refs = "", [], []
    mode = "front"                  # front -> abstract -> body -> refs -> appendix
    skip_level = 0                  # > 0: skipping an overridden section's doc text
    counters = {"Table": 0, "Figure": 0}
    app = ""                        # letter of the appendix being written
    consumed: set[int] = set()
    ack: list[str] = []
    several_appendices = sum(b.tag == "paragraph" and b.get("heading") == "2"
                             and plain(b).startswith("Appendix") for b in blocks) > 1
    lettrine_next = False
    i = 0
    while i < len(blocks):
        b, i0 = blocks[i], i
        i += 1
        if i0 in consumed:
            continue
        level = int(b.get("heading", 0)) if b.tag == "paragraph" else 0
        text = plain(b).strip() if b.tag in ("paragraph",) else ""
        if level == 1:
            title = para(b)
            continue
        if level:
            if skip_level and level <= skip_level:
                skip_level = 0
            if skip_level:
                continue
            if text == "Abstract":
                mode = "abstract"
                continue
            if mode == "front":
                continue
            if text == "Acknowledgments":
                mode = "ack"
                continue
            if text == "References":
                mode = "refs"
                continue
            name = re.sub(r"^\d+(\.\d+)*\s+", "", text)
            name_tex = re.sub(r"^\d+(\.\d+)*\s+", "", para(b))
            if text.startswith("Appendix"):
                app = re.match(r"Appendix ([A-Z])", text).group(1)
                mode = "appendix"
                counters = {"Table": 0, "Figure": 0}        # tables and figures restart per appendix
                name_tex = re.sub(r"^Appendix [A-Z]\.\s*", "", para(b))
                out += [r"\setcounter{table}{0}", r"\setcounter{figure}{0}",
                        rf"\renewcommand{{\thetable}}{{{app}\arabic{{table}}}}",
                        rf"\renewcommand{{\thefigure}}{{{app}\arabic{{figure}}}}",
                        rf"\section*{{Appendix{' ' + app if several_appendices else ''}: "
                        rf"{title_case(name_tex)}}}"]
            else:
                if mode == "abstract":
                    mode = "body"
                out.append((r"\section{%s}" if level == 2 else r"\subsection{%s}") % title_case(name_tex))
                lettrine_next = text.endswith("Introduction")
            for prefix, fname in OVERRIDES.items():
                if text.startswith(prefix):
                    body = (HERE / "sections" / fname).read_text()
                    for n in re.findall(r"%%TABLE:([A-Z]?\d+)%%", body):
                        counters["Table"] += 1
                        want = f"{app}{counters['Table']}" if mode == "appendix" else str(counters["Table"])
                        assert n == want, f"table order: placeholder {n}, expected {want}"
                        body = body.replace(f"%%TABLE:{n}%%", tables[n])
                    body = LINES.sub(verbatim_lines, body)
                    out.append(body)
                    skip_level = level
            del name
            continue
        if skip_level or mode == "front":
            continue
        if mode == "abstract":
            if b.tag == "paragraph" and text:
                abstract.append(para(b))
            continue
        if mode == "ack":
            if b.tag == "paragraph" and text:
                ack.append(para(b))
            continue
        if mode == "refs":
            if b.tag == "list":
                refs += [" ".join(para(p) for p in item if p.tag == "paragraph") for item in b]
            elif b.tag == "paragraph" and text.startswith("["):
                refs.append("NOTE:" + para(b))
            continue
        # body / appendix blocks
        if i0 in cap_of:
            kind, n, cap = cap_of[i0]
            counters[kind] += 1
            want = f"{app}{counters[kind]}" if mode == "appendix" else str(counters[kind])
            assert n == want, f"{kind} numbering: caption says {n}, position is {want}"
            if kind == "Table":
                out.append(tables[n])
            else:
                key = b.get("ref") if b.tag == "embed" else b.find("media").get("blob")
                out.append(figure_tex(key, cap))
            consumed.add(i0 + 1)
        elif b.tag == "paragraph":
            if not text:
                continue
            if text.startswith("[") and text.endswith("]"):
                body = re.sub(r"^\[(Author note\. )?", "", para(b))[:-1]
                out.append(rf"\authornote{{{body}}}")
            else:
                out.append(re.sub(r"^(\w)(\S*)", r"\\lettrine{\1}{\2}", lead_in(b)) if lettrine_next
                           else lead_in(b))
                lettrine_next = False
        elif b.tag == "list":
            items = list_tex(b)
            j = i
            while j < len(blocks) and blocks[j].tag == "list" and blocks[j].get("kind") == b.get("kind"):
                items += list_tex(blocks[j])        # two adjacent lists read as one
                consumed.add(j)
                j += 1
            env = "enumerate" if b.get("kind") == "ordered" else "itemize"
            out += [rf"\begin{{{env}}}", *items, rf"\end{{{env}}}"]
        elif b.tag == "codeBlock":
            out += [r"\[", plain(b), r"\]"]
        elif b.tag in ("table", "embed"):
            raise SystemExit(f"block {b.get('id')} ({b.tag}) has no caption paragraph after it")

    # AIAA order: numbered sections, appendices, acknowledgments, references (from refs.bib).
    if ack:
        out += [r"\section*{Acknowledgments}", *ack]
    out.append(r"\bibliography{refs}")
    preamble = PREAMBLE
    if not class_fonts and not subprocess.run(["kpsewhich", "binhex.tex"], capture_output=True,
                                              text=True).stdout.strip():
        # The class loads newtxtext and newtxmath, which need binhex.tex (TeX Live's plain-generic
        # collection). Without it, mark both as loaded and set the same Times design with fonts
        # that are installed. Install the collection to typeset with the class's own fonts.
        print("note: binhex.tex not found; substituting TeX Gyre Termes and mathptmx for newtx")
        preamble = preamble.replace(
            r"\documentclass[conf]{new-aiaa}",
            "\\makeatletter\\@namedef{ver@newtxtext.sty}{}\\@namedef{ver@newtxmath.sty}{}\\makeatother\n"
            r"\documentclass[conf]{new-aiaa}" "\n" r"\usepackage{mathptmx}\usepackage{tgtermes}\usepackage{amssymb}")
    head = [preamble, f"% {TITLE_NOTE}", rf"\title{{{title}}}",
            rf"\author{{{' and '.join(AUTHORS)}}}", rf"\affil{{{AFFILIATION}}}",
            r"\begin{document}", r"\maketitle", r"\begin{abstract}", " ".join(abstract),
            r"\end{abstract}"]
    body = "\n\n".join(out)
    body = re.sub(r"(https://[A-Za-z0-9./\-]*[A-Za-z0-9/])", r"\\url{\1}", body)   # breakable links
    parts = re.split(r"(\\begin\{Verbatim\}.*?\\end\{Verbatim\})", body, flags=re.S)
    body = "".join(p if k % 2 else aiaa_refs(p) for k, p in enumerate(parts))
    return "\n\n".join(head + [body, r"\end{document}"]) + "\n"


SMALL = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from", "as"}


def title_case(tex: str) -> str:
    """AIAA headings are in title case. Words with markup or digits are left alone."""
    out = []
    for k, w in enumerate(tex.split(" ")):
        plain_word = re.fullmatch(r"[A-Za-z][a-z]*([-'][A-Za-z][a-z]*)*[:,]?", w)
        if not plain_word or (k and w.lower().strip(":,") in SMALL and not out[-1].endswith(":")):
            out.append(w)
        else:
            out.append("-".join(x[:1].upper() + x[1:] for x in w.split("-")))
    return " ".join(out)


ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
SEC_OFFSET = 1          # the Nomenclature is Section I, so Section n of the doc is n + 1


def _sec(num: str) -> str:
    a, _, b = num.partition(".")
    return ROMAN[int(a) + SEC_OFFSET] + (f".{chr(64 + int(b))}" if b else "")


def aiaa_refs(tex: str) -> str:
    """Cross-references in AIAA form: Roman section numbers, and "Sec." and "Fig." except at
    the start of a sentence. The doc and the hand-written sections write "Section 6.5"."""
    def starts_sentence(m: re.Match) -> bool:
        before = tex[:m.start()].rstrip(" \n~")
        return not before or before[-1] in ".?!{}"

    def sec(m: re.Match) -> str:
        nums = re.sub(r"\d+(?:\.\d+)?", lambda n: _sec(n.group(0)), m.group(3) + (m.group(4) or ""))
        plural = m.group(1).endswith("s")
        word = (("Sections" if plural else "Section") if starts_sentence(m)
                else ("Secs." if plural else "Sec."))
        return f"{word}~{nums}"

    def fig(m: re.Match) -> str:
        if starts_sentence(m):
            return m.group(0)
        return ("Figs." if m.group(1) else "Fig.") + "~" + m.group(3)

    tex = re.sub(r"\bSection(s?)([ ~])(\d+(?:\.\d+)?)((?:(?:,| and| to|, and) \d+(?:\.\d+)?)*)",
                 lambda m: sec(re.match(r"(Sections?)([ ~])(\S+?)((?:(?:,| and| to|, and) \S+)*)$",
                                        m.group(0)) if False else _SecMatch(m)), tex)
    return re.sub(r"\bFigure(s?)([ ~])([A-D]?\d+)", fig, tex)


class _SecMatch:
    """Adapter so `sec` sees group 1 as the whole word; a plural takes the list that follows,
    a singular only its own number."""
    def __init__(self, m: re.Match):
        self.m = m

    def start(self) -> int:
        return self.m.start()

    def group(self, k: int):
        m = self.m
        return {1: "Section" + m.group(1), 3: m.group(3),
                4: m.group(4) if m.group(1) else ""}[k]


FALLBACK_NOTE = r"""% Fonts: the class loads newtxtext and newtxmath, which Overleaf has. If a local TeX Live
% lacks binhex.tex (collection plain-generic), put the next line BEFORE \documentclass and the
% one after it right AFTER \documentclass:
%   \makeatletter\@namedef{ver@newtxtext.sty}{}\@namedef{ver@newtxmath.sty}{}\makeatother
%   \usepackage{mathptmx}\usepackage{tgtermes}\usepackage{amssymb}
"""


def export_overleaf() -> Path:
    """A self-contained copy of the manuscript for Overleaf: main.tex with every figure under
    figures/, the class and bibliography style, and refs.bib, zipped as overleaf.zip."""
    import shutil
    import zipfile
    out = HERE / "overleaf"
    shutil.rmtree(out, ignore_errors=True)
    (out / "figures").mkdir(parents=True)
    tex = build(class_fonts=True)

    def local(m: re.Match) -> str:
        src = (HERE / m.group(2)).resolve()
        shutil.copy(src, out / "figures" / src.name)
        return f"{m.group(1)}{{figures/{src.name}}}"

    tex = re.sub(r"(\\includegraphics\[[^\]]*\])\{([^}]*)\}", local, tex)
    tex = tex.replace(r"\documentclass[conf]{new-aiaa}", FALLBACK_NOTE + r"\documentclass[conf]{new-aiaa}", 1)
    (out / "main.tex").write_text(tex)
    for name in ("new-aiaa.cls", "new-aiaa.bst", "refs.bib"):
        shutil.copy(HERE / name, out / name)
    (out / "README.txt").write_text(
        "Upload this zip to Overleaf (New Project > Upload Project). Compiler: pdfLaTeX; main file:\n"
        "main.tex. main.tex was generated from the paper draft doc by moc/paper/build_paper.py; edits\n"
        "made here are not carried back to the doc or to the repository.\n")
    zpath = HERE / "overleaf.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out))
    return zpath


def main() -> int:
    if "--overleaf" in sys.argv:
        print("written:", export_overleaf())
        return 0
    tex = build()
    (HERE / "main.tex").write_text(tex)
    print(f"written: {HERE / 'main.tex'} ({len(tex.split())} words of source)")
    print("names set as code:", sorted(k for k, v in seen_tokens.items() if v.startswith(r"\code")))
    print("names set as symbols:", sorted(k for k, v in seen_tokens.items() if not v.startswith(r"\code")))
    if "--no-pdf" in sys.argv:
        return 0
    for cmd in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]):
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, errors="replace")
        if p.returncode:
            print(p.stdout[-3000:])
            return 1
    log = (HERE / "main.log").read_text(errors="replace")
    for pat in ("Missing character", "Overfull \\hbox", "undefined", "multiply defined"):
        hits = [ln for ln in log.splitlines() if pat in ln]
        print(f"{pat}: {len(hits)}" + ("" if not hits else "  e.g. " + hits[0][:150]))
    pages = re.search(r"Output written on main.pdf \((\d+) pages", log)
    print("pages:", pages.group(1) if pages else "?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
