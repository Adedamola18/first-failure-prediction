#!/usr/bin/env bash
# Build Deliverable3_Report.pdf from the .md. Run make_figures.py first (it needs the results from ../code).
set -euo pipefail
cd "$(dirname "$0")"
pandoc Deliverable3_Report.md -o Deliverable3_Report.pdf --pdf-engine=xelatex "$@"
echo "Built $(pwd)/Deliverable3_Report.pdf"
