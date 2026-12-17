# Before the Build Breaks

Predicting the first failure in a GitHub Actions workflow before the run starts.

CI failures arrive in streaks. Once a workflow fails, the next run fails 56% of the time, against 2.8% after a pass. A model that copies the last result is therefore about 95% accurate on every run, yet it never warns about a new failure. This project predicts only the failure that starts a streak: the first failed run after a passing run.

The full write-up is in [`paper/paper.pdf`](paper/paper.pdf) (IEEE conference format, 11 pages).

---

## Results

Every model was scored by 5-fold cross-validation grouped by repository. Each run was tested once, by a model that never saw its project. The data holds 136,831 runs from 32 open-source projects, with 3,786 first failures (2.8%).

| Model | Average precision | Lift over random | Precision | Recall |
|---|---|---|---|---|
| Random guess | 0.028 | 1.0 | n/a | n/a |
| Copy the last result | 0.053 | 1.9 | n/a | n/a |
| Neural network, no history features | 0.041 | 1.5 | 4.0% | 64.0% |
| Random forest | 0.235 | 9.1 | 27.0% | 41.5% |
| XGBoost | 0.230 | 8.8 | 24.2% | 45.0% |
| Logistic regression | 0.228 | 8.6 | 29.3% | 34.5% |
| **Neural network (main model)** | **0.235** | **8.8** | **27.8%** | **39.1%** |

![Precision-recall curves of all models](code/results/figures/cv_pr.png)

Findings:

- First failures are predictable at about nine times random, on projects that the model never saw.
- The workflow history carries the signal. Without history features, the network falls to 0.041.
- The model choice matters little. The four models with history are within 0.007 of each other, and XGBoost is slightly ahead project by project.
- The models miss failures in stable workflows. All four miss the same 49% of first failures, so better features promise more than a better model.

---

## Approach

- **Target:** a run whose previous run in the same workflow passed. Its label is 1 for a failure and 0 for a pass. This removes the "copy the last result" shortcut by construction.
- **Features:** 31 features of the change, the trigger and the workflow history. Every feature is known at the creation time of the run. The history uses only runs that had finished by then, and automated tests check for leaks.
- **Models:** a two-layer neural network written by hand in NumPy, with backpropagation checked against finite differences. It is compared with a random forest, XGBoost, a logistic regression written in NumPy, and simple baselines.
- **Evaluation:** nested cross-validation grouped by repository, with significance tests per project, calibration, error analysis and ablations.

---

## Reproduce

The code, the setup steps and the run order are in [`code/README.md`](code/README.md). One command, `./run_all.sh`, rebuilds every result and figure in about 35 minutes on an Apple M1 Pro.

The dataset is not in this repository, because it is 195 MB. Download `final_research_dataset_MASTER.csv` from [Mendeley Data](https://data.mendeley.com/datasets/mggwn7rj9f/1) (Sanusi and Faruna, 2026).

---

## Repository layout

```
├── code/      Data pipeline, features, models, experiments, tests and saved results
└── paper/     The paper, its LaTeX source, figures and build script
```

---

## Versions

The first version used logistic regression as the main model. It is kept under the tag `v1-logistic-regression`.
