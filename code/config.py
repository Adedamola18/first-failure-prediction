"""Paths and constants shared by every script in the project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The CSV is 195 MB, so it is not copied into the project. Set ONSET_DATA to its path,
# or place (or link) it at data/final_research_dataset_MASTER.csv.
DATA_PATH = Path(os.environ.get('ONSET_DATA', ROOT / 'data' / 'final_research_dataset_MASTER.csv'))
RESULTS = ROOT / 'results'

SEED = 42
N_FOLDS = 5          # cross-validation folds, both protocols
TEST_FRACTION = 0.15  # Protocol A: the final 15% of runs, by time, tested once

# Figures from the dataset description (Deliverable 1), which the integrity check must reproduce
EXPECTED = {
    'rows': 303_079,
    'columns': 38,
    'runs_with_workflow': 189_463,
    'pass_fail_runs': 145_839,
    'failed_runs': 8_671,
    'workflows': 384,
    'repositories': 32,
    'eligible_runs': 136_831,
    'onsets': 3_786,
}
