"""Phase 1 check: the libraries import and the dataset file is the one the project expects."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH, EXPECTED  # noqa: E402


def test_libraries_import():
    import matplotlib, numpy, scipy, sklearn  # noqa: F401


def test_dataset_present():
    assert DATA_PATH.exists(), f'dataset not found at {DATA_PATH}; set ONSET_DATA'


@pytest.mark.skipif(not DATA_PATH.exists(), reason='dataset not available')
def test_dataset_shape():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    assert df.shape == (EXPECTED['rows'], EXPECTED['columns'])
    for col in ('workflow_id', 'conclusion', 'run_started_at', 'run_number', 'repo', 'head_sha'):
        assert col in df.columns
