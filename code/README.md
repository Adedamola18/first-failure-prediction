# Before the Build Breaks: code

This folder holds the code for the COMP-5011 final project. The project predicts the first failed run after a passing run (the onset) in GitHub Actions workflows.

## Setup

You need Python 3.14.

1. Create the environment and install the libraries:

   ```
   python3.14 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

2. Put the dataset in place. The file is `final_research_dataset_MASTER.csv` from Sanusi and Faruna (2026), Data in Brief. It is 195 MB, so it is not included. Use one of these options:
   - Copy or link it to `data/final_research_dataset_MASTER.csv`.
   - Set the `ONSET_DATA` environment variable to its full path.

3. Make sure that the setup works:

   ```
   .venv/bin/python -m pytest -q tests
   ```

   The tests read the CSV and confirm that it has 303,079 rows and 38 columns.

## Files

| File | Purpose |
|---|---|
| `data.py` | Phase 2: orders the runs by creation time and builds the eligible set and the onset label. Writes `results/phase2_summary.json`. |
| `features.py` | Phase 3: builds the change, trigger and history features (31 in total). Each feature uses only information known at the creation time of the run. It also runs the shuffled-label leakage test. Writes `results/features.pkl` and `results/phase3_leakage.json`. |
| `evaluation.py` | Phase 4: the metrics, bootstrap intervals, significance tests and plots. Metrics are average precision, precision at the 1% and 5% alert budgets, and precision, recall and F1 at a threshold. The tests are the per-repository Wilcoxon test with Holm correction. |
| `splits.py` | Phase 4: Protocol A (by time) and Protocol B (whole repositories held out), each with 5-fold cross-validation |
| `models.py` | Phase 5: the six models. M3 and M5 are logistic regression written in numpy and trained by full-batch gradient descent. Newton-Raphson and scikit-learn solve the same loss as a comparison. Writes `results/phase5_models.json` and the convergence plot. |
| `experiments.py` | Phase 6: tunes lambda and the thresholds by cross-validation, scores the Protocol A test set once, runs Protocol B, and tests H1 to H5. Writes `results/phase6_*.json` and the figures. It runs in about 3 minutes. |
| `ablations.py` | Phase 7: the six ablations on the Protocol A split. Writes `results/phase7_ablations.json` and the ablation chart. It runs in about 2 minutes. |
| `jin_servant.py` | A Jin and Servant (ICSE 2020) style predictor on this data: a random forest with a 20:1 class weight on changed lines and changed files, scored with both protocols. Writes `results/jin_servant_baseline.json`. It runs in about 10 seconds. |
| `config.py` | Paths, the random seed, fold count, and the figures that the data must reproduce |
| `requirements.txt` | Exact library versions |
| `tests/` | Automated tests, one file per phase |
| `results/` | Tables and figures that the scripts write |
