#!/usr/bin/env python3
"""Measure how many pages each main-text section of the Ariadne paper takes (TMLR: 12 pages of main text before the
references is the threshold for the 2-week review; the authors aim at about 10).

Copies the report working tree (without .git and build directories) to a temporary directory, inserts position marks
(\\pdfsavepos) before every \\section and \\subsection of the main text and before the bibliography, builds it with latexmk
and prints the page and position of every mark and the length of every section in pages. Lengths include the floats
that land inside a section, so they are approximate; the total (title to references) is exact. The report folder is
not changed.

usage: python scripts/joint/paper_page_lengths.py [REPORT_DIR] [--main paper.tex] [--keep DIR]
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile

TEXBIN = ("/path/to/software/stacks/2025-06/linux-ubuntu22.04-x86_64_v3/gcc-12.2.0/"
          "texlive-20240312-kjn7m7kzm3dxflkimh5zkaesukneeh5p/bin/x86_64-linux")

HOOKS = r"""
\makeatletter
\newif\ifmeasure \measuretrue
\newcommand\mpos[3]{}
\newcommand\mp@write[1]{\write\@auxout{\string\mpos{#1}{\thepage}{\the\pdflastypos}}}
\newcommand\markpos[1]{\ifmeasure\edef\mp@name{#1}\pdfsavepos\expandafter\mp@write\expandafter{\mp@name}\fi}
\AtBeginDocument{%
  \let\mp@origsection\section
  \let\mp@origsubsection\subsection
  \renewcommand\section{\markpos{S\the\numexpr\value{section}+1\relax}\mp@origsection}%
  \renewcommand\subsection{\markpos{s\arabic{section}.\the\numexpr\value{subsection}+1\relax}\mp@origsubsection}%
  \message{MPGEOM \the\paperheight\space\the\voffset\space\the\topmargin\space\the\headheight\space\the\headsep\space\the\textheight}%
}
\makeatother
"""


def sp(s):
    return float(re.match(r"(-?[\d.]+)pt", s).group(1)) * 65536.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="?", default="./report")
    ap.add_argument("--main", default="paper.tex")
    ap.add_argument("--keep", default=None, help="build in this directory and keep it (default: a temporary one)")
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix="paper_pages_")
    src = os.path.join(work, "src")
    if os.path.exists(src):
        shutil.rmtree(src)
    shutil.copytree(os.path.abspath(a.report), src,
                    ignore=shutil.ignore_patterns(".git", "build", "build_*", "*.pdf_tex"))
    text = open(os.path.join(src, a.main)).read()
    i = text.index(r"\begin{document}")
    text = text[:i] + HOOKS + text[i:]
    j = text.index(r"\bibliographystyle")
    text = text[:j] + "\\par\\markpos{REFS}\\measurefalse\n" + text[j:]
    open(os.path.join(src, "_measure.tex"), "w").write(text)
    out = os.path.join(work, "out")
    env = dict(os.environ, PATH=TEXBIN + ":" + os.environ["PATH"])
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={out}",
                        "_measure.tex"], cwd=src, env=env, capture_output=True, text=True)
    log = open(os.path.join(out, "_measure.log"), errors="replace").read()
    if r.returncode != 0:
        print("latexmk failed; tail of the log:\n" + log[-3000:])
        raise SystemExit(1)
    ph, vo, tm, hh, hs, th = (sp(x) for x in re.search(r"MPGEOM (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)", log).groups())
    top = ph - (72.27 * 65536 + vo + tm + hh + hs)  # y of the top of the text block, from the bottom of the page
    aux = open(os.path.join(out, "_measure.aux")).read().splitlines()
    marks, titles = [], {}
    for line in aux:
        m = re.match(r"\\mpos\{(.+?)\}\{(\d+)\}\{(-?\d+)\}", line)
        if m:
            page, y = int(m.group(2)), int(m.group(3))
            marks.append((m.group(1), page, page - 1 + (top - y) / th))
        m = re.match(r"\\newlabel\{sec:[^}]*\}\{\{([\d.]+)\}\{\d+\}\{([^}]*)\}", line)
        if m:
            titles.setdefault(m.group(1), m.group(2))
    print(f"{'mark':6s} {'page':>4s} {'at':>6s} {'length':>7s}  title")
    for k, (name, page, pos) in enumerate(marks):
        length = f"{marks[k + 1][2] - pos:7.2f}" if k + 1 < len(marks) else " " * 7
        title = "(references start)" if name == "REFS" else titles.get(name[1:], "")
        print(f"{name:6s} {page:4d} {pos:6.2f} {length}  {title}")
    refs = [p for n, _, p in marks if n == "REFS"][0]
    pages = re.search(r"Output written on .*?\((\d+) pages", log, re.S).group(1)  # TeX wraps long paths
    print(f"\nmain text (title to references): {refs:.2f} pages; PDF {pages} pages")
    big = [o for o in re.findall(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)", log) if float(o) > 5]
    print(f"overfull hboxes > 5pt: {len(big)}")
    undef = sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' .*undefined", log)))
    print(f"undefined refs/cites: {len(undef)}" + (": " + ", ".join(undef[:15]) if undef else ""))
    print(f"PDF: {os.path.join(out, '_measure.pdf')}")
    if not a.keep:
        shutil.rmtree(src)


if __name__ == "__main__":
    main()
