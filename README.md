# Before the Build Breaks

COMP-5011 final project: predicting the first failure in GitHub Actions workflows, before the run starts.

This version compares a neural network written by hand in NumPy, a random forest, XGBoost and the Deliverable 2 logistic regression, all scored by 5-fold cross-validation grouped by repository over the whole dataset. The earlier version, with logistic regression as the main model, is kept under the tag `v1-logistic-regression`. The final report is in `report/`.

## Folders

| Folder | Contents |
|---|---|
| `code/` | The data pipeline, features, models, experiments and results. Start with `code/README.md`. |
| `deliverable2/` | The Deliverable 2 proposed methodology and the files that build it. |
| `report/` | The final report (Deliverable 3) and the files that build it. |
| `presentation/` | The slides, the speaker notes and the exported PowerPoint. |

## Data

The dataset is not in this repository, because it is 195 MB. It is `final_research_dataset_MASTER.csv` from Sanusi and Faruna (2026), on Mendeley Data. `code/README.md` explains where to put it.
