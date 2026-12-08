#!/usr/bin/env bash
# Build Deliverable2_Proposed_Methodology.pdf from the .md. Run stats.py and make_figures.py first.
# If Manrope is not installed, the build falls back to Helvetica Neue.
set -euo pipefail
cd "$(dirname "$0")"
build() { pandoc Deliverable2_Proposed_Methodology.md -o Deliverable2_Proposed_Methodology.pdf --pdf-engine=xelatex "$@"; }
if ! log=$(build "$@" 2>&1); then
  if grep -q "cannot be found" <<<"$log"; then build -V mainfont="Helvetica Neue" "$@"; else echo "$log" >&2; exit 1; fi
fi
echo "Built $(pwd)/Deliverable2_Proposed_Methodology.pdf"
