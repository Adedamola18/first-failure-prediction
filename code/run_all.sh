#!/bin/sh
# Rebuilds every result and figure, in order. Needs the .venv and the dataset (see README.md). About 1 hour on a laptop.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY -m pytest -q tests
[ -f results/features.pkl ] || $PY features.py
$PY data.py
$PY evaluation.py
$PY experiments.py
$PY analysis.py
$PY ablations.py
$PY jin_servant.py
$PY extra_checks.py
$PY report_figures.py
