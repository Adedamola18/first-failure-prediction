#!/usr/bin/env bash
# Build Deliverable3_Report_IEEE.pdf. It takes the figures from code/report_figures.py when they are there.
set -euo pipefail
cd "$(dirname "$0")"
[ -d ../../code/results/report_figures ] && cp ../../code/results/report_figures/*.pdf figures/
for _ in 1 2 3; do xelatex -interaction=nonstopmode -halt-on-error Deliverable3_Report_IEEE.tex >/dev/null; done
grep -E "Overfull|undefined|multiply|Output written" Deliverable3_Report_IEEE.log || true
rm -f Deliverable3_Report_IEEE.{aux,log,out}
