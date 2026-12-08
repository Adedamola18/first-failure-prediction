---
title-meta: "Before the Build Breaks: Deliverable 2 - Proposed Methodology"
author-meta: "Damola Olutoke"
geometry: margin=2cm
fontsize: 10pt
mainfont: "Manrope"
monofont: "Menlo"
colorlinks: true
header-includes:
  - \renewcommand{\arraystretch}{1.2}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{etoolbox}
  - \AtBeginEnvironment{longtable}{\small}
  - \setlength{\parskip}{3pt}
  - \usepackage{caption}
  - \captionsetup{font=small,skip=3pt}
  - \makeatletter\renewcommand\section{\@startsection{section}{1}{\z@}{-8pt}{3pt}{\normalfont\large\bfseries}}\makeatother
---

```{=latex}
\begin{flushleft}
{\LARGE\bfseries Before the Build Breaks: Predicting the First Failure in GitHub Actions}\\[6pt]
{\large Deliverable 2 - Proposed Methodology}\\[3pt]
COMP-5011 Machine Learning \& Neural Networks \quad|\quad Damola Olutoke \quad|\quad Student ID: 1348610
\end{flushleft}
```

# (a) Proposed approach

On GitHub Actions, failures arrive in streaks. Once a workflow fails, it tends to keep failing until someone fixes it. This project predicts the onset of a streak, the first failed run after a passing one, using only information fixed before the run starts. Runs are ordered within each workflow, and skipped and cancelled runs are removed. A run whose predecessor passed is eligible. If an eligible run fails, the target is 1. That gives 3,786 positives among 136,831 eligible runs, a prevalence of 2.8 per cent.

![Eight real runs of one curl/curl workflow \cite{sanusi}. Solid red runs are onsets, the prediction target. The hatched run follows a failure, so it is excluded.](figures/fig1_sequence.png){width=100%}

Restricting the target this way is the first design decision. Across all runs the previous outcome dominates, because after a failure the next run fails 56.1 per cent of the time. Conditioning on a passing predecessor removes that signal by construction. Any performance that survives must come from the change itself or from longer-range history.

Features fall into four groups, three used as inputs and one excluded.

| Group | Features | Role |
|:-------------|:-------------------------------------------------------|:-------------|
| A. Change | additions, deletions, churn, files modified, message length, merge flag, parents, time since last commit, log(1+churn), churn per file, same-commit flag | Model input |
| B. Trigger | event (one-hot), default-branch indicator, run attempt | Model input |
| C. History | failure rate over the last 5, 10 and 20 runs, EWMA failure rate, runs and time since last failure, time since previous run, prior run count, prior repository onset rate | Model input, the proposed addition |
| D. Excluded | duration, updated_at, conclusion, status, names, emails, actor logins, message text, repository identity | Post-run, personal data, or a shortcut |

The prior repository onset rate uses only earlier runs of that repository, so it is known at prediction time. It can still act as a stand-in for repository identity, so one ablation removes it and measures what it carries.

A worked example. For one workflow, with the failure rate computed only over the runs strictly before each row:

| Run | Outcome | Eligible | y | Failure rate, 5 prior runs |
|:------|:----------|:---------------------------|:------------|:----------------------|
| 1 | pass | no (no predecessor) | - | undefined |
| 2 | pass | yes | 0 | 0.00 |
| 3 | fail | yes | 1 (onset) | 0.00 |
| 4 | fail | no (predecessor failed) | - | 0.33 |
| 5 | pass | no (predecessor failed) | - | 0.50 |
| 6 | pass | yes | 0 | 0.40 |

Only runs 2, 3 and 6 are eligible and only run 3 is positive. Runs 4 and 5 are dropped because their predecessor failed, which is the population where persistence already knows the answer. No value on a row is derived from anything below it.

Six configurations are evaluated: three reference rules that involve no learning, and three learned models (M3 to M5 below). Features are standardised on training statistics first. Unscaled inputs, from a binary merge flag to five-figure churn, make the optimisation badly conditioned. The decision threshold is selected by cross-validation, not left at 0.5. Two rules are used: the threshold that maximises F1, and a fixed alert budget that flags the top 1 and 5 per cent of runs by predicted probability.

| Model | Specification | Role |
|:--------------------------------|:-----------------------------------|:-------------------------|
| M0 Always pass | Predicts pass for every run | What accuracy is worth at this base rate |
| M1 Persistence | Repeats the previous outcome of the workflow | The shortcut the retargeting removes |
| M2 Prevalence | Flags runs at random at the training base rate | Floor for precision-recall metrics |
| M3 Logistic regression, A and B | L2-regularised, class-weighted, batch gradient descent | Learned baseline without history |
| M4 Random forest, A to C | Class-weighted, configuration from GHA-BFP \cite{li} | Tests whether a linear model is the limit |
| M5 Logistic regression, A to C | M3 plus history features and a tuned threshold | The proposed model |

# (b) Proposed improvement

The improvement is not a new algorithm. It is four changes to how the problem is posed and judged, and each one answers a documented weakness in existing work.

| Change | Existing work | This project | Why it helps |
|:-----------------------|:------------------------|:------------------------|:------------------------|
| 1. Retargeting | Most studies predict every run, where persistence scores well \cite{talebzadeh}. The one onset study used Travis CI \cite{jin}, since displaced by GitHub Actions \cite{golzadeh}. | Predicts only the first failure after a pass, per workflow, on GitHub Actions. | Removes persistence, which is 94.8 per cent accurate and finds no onsets. A streak starts in one workflow while the others stay green. |
| 2. Leakage-safe history | History helps \cite{chen} but invites temporal leakage \cite{mishra}. | History uses only earlier runs of the same workflow, guarded by two tests. | No gain can come from the future. |
| 3. Honest evaluation | Accuracy, which sits at the success rate: 83.30 against 83.2 per cent \cite{mishra}. | Average precision over a prevalence floor, against persistence, on later periods and unseen repositories. | At 97.2 per cent negatives, accuracy rewards predicting nothing (Figure 2). |
| 4. Decomposition | Not reported. | Onsets on an unchanged commit (14 per cent) are reported separately. | Measures what history alone contributes. |

![Two rules that look strong on accuracy and find nothing. Both exceed 94 per cent accuracy on every-run prediction, and neither identifies a single onset.](figures/fig2_accuracy_trap.png){width=100%}

Scope of the claims. The contribution is a new prediction target and an evaluation protocol for GitHub Actions, tested with standard learners. Any gain therefore traces to the formulation, not to model complexity. Commit metrics are tested as one signal among three feature groups. The results cover the 32 public repositories and fourteen months in the dataset. Protocol B measures how far they transfer to repositories the model has not seen.

# (c) Research hypothesis

Each hypothesis has a criterion that can be checked against the output. Two of them predict degradation or a null result. The brief asks for hypotheses that are reasonable and testable, not hypotheses that must hold.

|    | Hypothesis | Criterion for support |
|:---|:-----------------------------------|:-----------------------------------------------|
| H1 | Every-run performance is dominated by persistence | A learned every-run model beats persistence accuracy by under 2 points, while persistence recalls no onsets |
| H2 | Onsets are predictable above the base rate | Average precision on the chronological test exceeds 0.056, twice prevalence, with a bootstrap interval excluding 0.028 |
| H3 | History features add signal beyond change and trigger features | Adding group C lifts average precision by at least 20 per cent in relative terms |
| H4 | Performance degrades on unseen repositories | Mean average precision under Protocol B is at least 25 per cent lower, relative, than under Protocol A |
| H5 | Unchanged-commit onsets are near-unpredictable | On the same-commit subgroup, average precision is not significantly above prevalence |

# (d) Experimental design

![The pipeline, from the source file to the reported metrics.](figures/fig3_pipeline.png){width=100%}

Preparation. Rows without a workflow identifier are removed, because runs that cannot be grouped cannot be ordered into streaks. Rows whose conclusion is neither success nor failure are removed. Runs are ordered within each workflow by start time, with the run number breaking ties. Two integrity checks run first. The reconstructed streak statistics must reproduce the Deliverable 1 figures, and no eligible row can have a predecessor with a later start time.

Training. M3 and M5 minimise class-weighted cross-entropy with an L2 penalty. Class weights are inversely proportional to frequency. The 2.8 per cent of rows that are onsets then carry as much of the loss as the rest. The gradient is the transposed design matrix times the weighted residuals, averaged, plus lambda times the weights. Each step subtracts the learning rate times that gradient. The loss is convex, so batch gradient descent reaches the global optimum with a small enough step. The learning rate starts at 0.1 and decays after the loss stalls. Training stops at a relative loss change below 1e-6 or after 5,000 iterations. Lambda is selected by cross-validation over a logarithmic grid from 1e-4 to 1e2. The convergence curve is logged, and the coefficients are checked against a library solver.

Splitting. Two protocols answer two questions and are reported separately. Protocol A is chronological. The final 15 per cent of runs is held out and used once, for testing. Lambda and the threshold are tuned by five-fold forward-chaining cross-validation over the first 85 per cent. Each fold trains on earlier runs and validates on the slice that follows. Protocol B is a grouped five-fold cross-validation with the repository as the group. Each fold holds out about six repositories entirely, and time order is kept inside each fold. Inside each fold, lambda and the threshold are tuned on the training repositories only, so held-out repositories never influence tuning. A shuffled split on time-ordered data leaks future runs into training, so neither protocol uses one. No repository identifier is ever an input. Protocol A asks whether the model works tomorrow on a known repository. Protocol B asks whether it transfers to one never seen.

![Onset rate by repository, for the 27 repositories with at least 500 eligible runs. The spread, from zero to 23.6 per cent, is why whole repositories are held out and repository identity is never an input.](figures/fig4_onset_by_repo.png){width=100%}

Metrics and comparison. Average precision is primary, with the prevalence of 0.028 drawn on every plot as the floor. Precision at the fixed alert budget, precision, recall and F1 at the tuned threshold, and a calibration curve are also reported. Accuracy appears once, for comparison with the every-run literature. The baselines are M0 to M4 from Section (a). Point estimates carry 95 per cent bootstrap intervals from 1,000 resamples. Each model is compared with each baseline per repository, using a Wilcoxon signed-rank test. This avoids treating 136,831 correlated runs as independent. A Holm correction covers the five hypotheses.

Six ablations follow:

1. cumulative feature groups, with and without the prior repository onset rate,
2. history window of 5, 10 and 20 runs,
3. class weighting on and off,
4. the two threshold rules,
5. the minimum-history rule at zero, five and ten prior runs,
6. the same-commit subgroup.

# (e) Implementation plan

![The eight implementation steps, in order. The evaluation code and the leakage tests exist before any model is trained.](figures/fig5_plan.png){width=100%}

The code uses Python with pandas and numpy, scikit-learn for the random forest, the metrics and the grouped splitter, and matplotlib for figures. The logistic regression and its optimiser are written in numpy. A library solver runs alongside only as a correctness check. History features use shifted cumulative statistics in one sorted group-by pass over about 190,000 rows, not row-wise loops.

Three challenges are anticipated.

- Temporal leakage invalidates results instead of weakening them, so two tests guard it. An assertion checks on sampled rows that every history value comes from an earlier run of the same workflow. A label-shuffling test permutes the target, and performance must then fall to the prevalence baseline.
- Class imbalance is handled by class weights and threshold selection. Synthetic oversampling (SMOTE) is not used, because it fabricates commits that never existed and mixes examples across time.
- Repositories differ, with onset rates from zero to 23.6 per cent. For this reason repository identity is excluded, Protocol B exists, and results are reported per repository.

# Justification of design choices

Decisions not already justified in Section (b) map to the following evidence.

| Decision | Basis |
|:-----------------------------|:------------------------------------------------------------|
| Exclude post-run columns | The leakage taxonomy names post-outcome fields as a main source of inflated results \cite{mishra} |
| Chronological and grouped splits, never shuffled | Chen et al. \cite{chen} and Saidani et al. \cite{saidani} evaluate in time order. Hong et al. \cite{hong} found the repository to be the main factor at Atlassian |
| Random forest as the learned baseline | GHA-BFP reports random forest as its strongest model on GitHub Actions \cite{li} |
| Average precision, not accuracy or ROC area | Precision-recall curves are more informative than ROC curves under heavy class imbalance \cite{davis,saito} |
| Class weights, not synthetic oversampling | SMOTE interpolates between positives and mixes examples across time |

```{=latex}
{\small
\begin{thebibliography}{99}
\setlength{\itemsep}{1pt}
\bibitem{sanusi} F. A. Sanusi and J. O. Faruna, ``An empirical dataset combining repository metrics and pipeline workflows for predictive software analytics,'' \emph{Data in Brief}, vol. 68, Art. no. 113128, 2026.
\bibitem{li} J. Li, Y. Zhang, T. Wang, and Y. Wu, ``GHA-BFP: Framework for automated build failure prediction in GitHub Actions,'' in \emph{Proc. APSEC}, 2024.
\bibitem{talebzadeh} A. Talebzadeh Bardsiri, T. Mens, A. Decan, T. Degueule, and J.-R. Falleri, ``Stuck on red? Understanding GitHub Actions failing streaks,'' arXiv:2610.41863, 2026.
\bibitem{jin} X. Jin and F. Servant, ``A cost-efficient approach to building in continuous integration,'' in \emph{Proc. ICSE}, 2020.
\bibitem{golzadeh} M. Golzadeh, A. Decan, and T. Mens, ``On the rise and fall of CI services in GitHub,'' in \emph{Proc. SANER}, 2022.
\bibitem{chen} B. Chen, L. Chen, C. Zhang, and X. Peng, ``BuildFast: History-aware build outcome prediction for fast feedback and reduced cost in continuous integration,'' in \emph{Proc. ASE}, 2020.
\bibitem{mishra} L. N. Mishra, A. Rangari, S. Nagrare, and S. K. Nayak, ``A taxonomy for detecting and preventing temporal data leakage in machine learning-based build prediction: A dual-platform empirical validation,'' \emph{PLOS ONE}, vol. 21, no. 5, Art. no. e0340167, 2026.
\bibitem{saidani} I. Saidani, A. Ouni, and M. W. Mkaouer, ``Improving the prediction of continuous integration build failures using deep learning,'' \emph{Automated Software Engineering}, 2022.
\bibitem{hong} Y. Hong, C. Tantithamthavorn, J. Pasuksmit, et al., ``Practitioners' challenges and perceptions of CI build failure predictions at Atlassian,'' arXiv:2402.09651, 2024.
\bibitem{davis} J. Davis and M. Goadrich, ``The relationship between precision-recall and ROC curves,'' in \emph{Proc. ICML}, 2006.
\bibitem{saito} T. Saito and M. Rehmsmeier, ``The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,'' \emph{PLOS ONE}, vol. 10, no. 3, Art. no. e0118432, 2015.
\end{thebibliography}
}
```
