"""Integrity check for paper/main.tex: every result must come from a generated macro.

1. Every macro that main.tex uses and that numbers.tex is expected to define is defined there.
2. Digits typed directly in the prose are listed. Allowed: the bibliography, labels, references,
   file names and the design constants named in ALLOWED (method notation such as r=0, 224^2, 95%).

Exit code 1 if a macro is undefined or an unexpected digit appears.
Usage: python scripts/check_paper.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"

# Notation and fixed design facts, not results: rates on the r axis (preregistered grid), image
# size, CI level, seed 0 of the first pilot, the r=0 reference, log/size notation in equations.
ALLOWED = [r"\$r=(0|4|8|12|16)\$", r"\$224\^2\$", r"95\\%", r"seed 0", r"CIFAR-100", r"INT8", r"\bH[12]\b",
           r"\bT4s\b", r"\(\d\)", r"_[UR]\((0|r)\)", r"\$>0\$", r"\*\*/\*\.json", r"^\s*$"]

LATEX_BUILTINS = set("""documentclass usepackage input title author date begin end maketitle section subsection
paragraph textbf emph texttt cite ref label caption centering includegraphics IfFileExists fbox linewidth
bibitem small large mathrm log geq times frac left right item thebibliography equation figure table
dagger newcommand mathbf textwidth hline toprule midrule bottomrule textit footnote url href and""".split())


def main() -> int:
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", (PAPER / "numbers.tex").read_text(encoding="utf-8")))
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    body = tex.split(r"\begin{thebibliography}")[0]
    body = re.sub(r"(?m)(?<!\\)%.*$", "", body)
    used = set(re.findall(r"\\([A-Za-z]+)", body))
    missing = sorted(u for u in used if u not in defined and u not in LATEX_BUILTINS
                     and not re.fullmatch(r"(textbf|section)\w*", u) and len(u) > 1)
    known_latex = {"hidelinks", "T", "fontenc", "geometry", "amsmath", "booktabs", "graphicx", "xcolor",
                   "hyperref", "twocolumn", "pt", "margin", "in"}
    missing = [m for m in missing if m not in known_latex]
    # strip things that legitimately contain digits
    prose = re.sub(r"\\(input|label|ref|cite|includegraphics|IfFileExists|usepackage|documentclass)(\[[^\]]*\])?\{[^}]*\}", "", body)
    prose = re.sub(r"\\[A-Za-z]+", "", prose)  # macro names
    for pat in ALLOWED:
        prose = re.sub(pat, "", prose, flags=re.M)
    digits = [(i + 1, ln.strip()) for i, ln in enumerate(prose.splitlines()) if re.search(r"\d", ln)]
    print("macros used but not generated:", missing or "none")
    print("lines with typed digits:", len(digits))
    for n, ln in digits:
        print(f"  {n}: {ln[:110]}")
    return 1 if missing or digits else 0


if __name__ == "__main__":
    sys.exit(main())
