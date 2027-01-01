#!/usr/bin/env bash
# Compile the IEEE journal two-column report in docs/report_ieee/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_DIR="$(cd "${SCRIPT_DIR}/../ieee_template" && pwd)"

export TEXINPUTS="${TEMPLATE_DIR}//:${TEXINPUTS:-}"
export BSTINPUTS="${TEMPLATE_DIR}/bibtex//:${BSTINPUTS:-}"

cd "${SCRIPT_DIR}"
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report_ieee main.tex
bibtex report_ieee
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report_ieee main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report_ieee main.tex

rm -f report_ieee.aux report_ieee.bbl report_ieee.blg report_ieee.log report_ieee.out

echo "============================================================"
echo " [OK] Built ${SCRIPT_DIR}/report_ieee.pdf"
pdfinfo report_ieee.pdf | grep -E "Pages|Page size"
echo "============================================================"
