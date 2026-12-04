#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python ../src/paper_results.py
pdflatex -interaction=nonstopmode -halt-on-error articulo_LNCS.tex
/usr/bin/bibtex.original articulo_LNCS
pdflatex -interaction=nonstopmode -halt-on-error articulo_LNCS.tex
pdflatex -interaction=nonstopmode -halt-on-error articulo_LNCS.tex
