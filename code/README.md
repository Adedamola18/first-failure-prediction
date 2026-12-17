# Predicting the First Failure in GitHub Actions

COMP-5011 Final Project · Damola Olutoke · Student ID 1348610.

## How to reproduce

You need Python 3.14. Run these commands in the `code/` folder.

1. Create the environment and install the libraries:

   ```bash
   python3.14 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

2. Download `final_research_dataset_MASTER.csv` (195 MB) from [Mendeley Data](https://data.mendeley.com/datasets/mggwn7rj9f/1).

   Put it in a folder named `data/`. To keep it somewhere else, set the `ONSET_DATA` environment variable to its full path.

3. Make sure that the setup works. The tests take less than a minute, and they also check that the dataset is the right one:

   ```bash
   .venv/bin/python -m pytest -q tests
   ```

4. Rebuild every result and figure. Allow up to one hour:

   ```bash
   ./run_all.sh
   ```

5. Compare the scores with the report. The main scores are in `results/cv_results.json`, under `summary`. The figures are in `results/report_figures/`.

---

## Steps

`run_all.sh` runs these steps in order. To run one script alone, use `.venv/bin/python <script>`.

| Step | Script | What it does | Time on M1 Pro |
|---|---|---|---|
| 1 | `pytest -q tests` | Runs the 37 automated tests | 22 s |
| 2 | `features.py` | Builds the 31 features and runs the leakage test. If `results/features.pkl` exists, `run_all.sh` skips this step. | 13 s |
| 3 | `data.py` | Summarizes the eligible runs and the labels | 2 s |
| 4 | `evaluation.py` | Tries the metrics and plots on a stand-in model | 1 min 18 s |
| 5 | `experiments.py` | Tunes and scores the models, and tests hypotheses H1 to H5 | about 20 min |
| 6 | `analysis.py` | Error analysis and feature importance of M6 | 37 s |
| 7 | `ablations.py` | Changes one part of M6 at a time and scores it again | about 9 min |
| 8 | `jin_servant.py` | Scores a two-feature version of the Jin and Servant (2020) predictor | 27 s |
| 9 | `extra_checks.py` | Seven checks behind statements in the report | 58 s |
| 10 | `report_figures.py` | Draws the report figures from the saved results | 3 s |

---

## Models and testing

The code predicts the first failed run after a passing run, before the run starts. It compares eight models:

| Model | Role |
|---|---|
| M0 Always pass, M1 Copy the last result, M2 Random guess | Simple baselines |
| M3 Neural network, no history | Shows what the history features add |
| M4 Random forest, M5 XGBoost | Strong tree models |
| M6 Neural network, written by hand in NumPy | Main model |
| M7 Logistic regression, written by hand in NumPy | Linear baseline |

There is no separate test set. Each of the five folds holds out whole repositories, so every run is tested exactly once, by a model that never saw its repository. Inside each fold, a 3-fold cross-validation on the training repositories chooses the settings and the alarm threshold.

---

## Project structure

```
code/
├── run_all.sh           Runs every step in order
├── requirements.txt     Exact library versions
├── config.py            Paths, seed, fold count and expected dataset counts
├── data.py              Orders the runs and labels the first failures
├── features.py          Change, trigger and history features
├── splits.py            Grouped folds and time-ordered folds
├── models.py            The eight models, M0 to M7
├── evaluation.py        Metrics, confidence intervals, significance tests, plots
├── experiments.py       Main experiments
├── analysis.py          Error analysis
├── ablations.py         Ablations
├── jin_servant.py       Comparison with earlier work
├── extra_checks.py      Extra checks for the report
├── report_figures.py    Report figures
├── tests/               Automated tests
├── data/                The dataset (not included)
└── results/             Scores and figures that the scripts write
```

---

## Environment and dataset

| Item | Value |
|---|---|
| Random seed | 42, set in `config.py` |
| Dataset | Sanusi and Faruna (2026), version 1, DOI [10.17632/mggwn7rj9f.1](https://doi.org/10.17632/mggwn7rj9f.1) |
| Dataset SHA-256 | `b6a89418e39e6144f4ac71496256474c7bc27651e099557fe074d7798da1e73e` |
| Computer | Apple MacBook Pro, M1 Pro processor, 16 GB memory, macOS 15.7.2 |
| Software | Python 3.14.8, with the exact library versions in `requirements.txt` |
