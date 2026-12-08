---
title-meta: "Before the Build Breaks: Predicting the First Failure in GitHub Actions"
author-meta: "Damola Olutoke"
geometry: margin=2cm
fontsize: 10pt
mainfont: "Trebuchet MS"
monofont: "Menlo"
colorlinks: true
header-includes:
  - \renewcommand{\arraystretch}{1.2}
  - \usepackage{float}
  - \usepackage{tabularx}
  - \setlength{\intextsep}{6pt plus 2pt minus 2pt}
  - \floatplacement{figure}{H}
  - \usepackage{etoolbox}
  - \AtBeginEnvironment{longtable}{\small}
  - \setlength{\parskip}{3pt}
  - \usepackage{caption}
  - \captionsetup{font=small,labelfont={bf,up},textfont=it,skip=3pt}
  - \makeatletter\renewcommand\section{\@startsection{section}{1}{\z@}{-8pt}{3pt}{\normalfont\large\bfseries}}\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-6pt}{2pt}{\normalfont\normalsize\bfseries}}\makeatother
---

```{=latex}
\begin{flushleft}
{\fontsize{16}{20}\selectfont Before the Build Breaks: Predicting the First Failure in GitHub Actions}\\[8pt]
{\large COMP-5011 Machine Learning \& Neural Networks}\\[2pt]
{\large Damola Olutoke | 1348610}
\end{flushleft}
```

```{=latex}
\raggedbottom\setlength{\parskip}{5pt}
\makeatletter\def\@listi{\leftmargin\leftmargini\topsep 2pt\partopsep 0pt\parsep 0pt\itemsep 1pt}\let\@listI\@listi\@listi\makeatother
```

# Problem definition

In continuous integration, every code change triggers a workflow that builds and tests the project. On GitHub Actions, failures arrive in streaks: once a workflow fails, it often keeps failing until someone fixes it. This project predicts the onset of a failing streak, meaning the first failed run after a passing one, using only information available before the run starts. It is a supervised binary classification problem.

**Motivation:** The onset is the failure worth predicting. Later failures in a streak are already visible to the team, while a warning before the first one lets a developer check the change. It is also an honest target. On this data, always predicting a pass is 94.1% accurate and repeating the last outcome is 94.8% accurate, yet neither predicts a single onset.

```{=latex}
\noindent\begin{minipage}{\textwidth}
\textbf{Research questions:}\par\vspace{2pt}
\begin{enumerate}\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}
\item How much of every-run performance is explained by repeating the last outcome?
\item Can onsets be predicted from pre-run information better than chance?
\item Does that hold on later runs and on repositories the model has not seen?
\end{enumerate}
\end{minipage}
```

# Literature review

```{=latex}
{\renewcommand{\arraystretch}{1.25}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}p{3.3cm}|>{\raggedright\arraybackslash}X|>{\raggedright\arraybackslash}p{3.6cm}|}
\hline
\textbf{Paper} & \textbf{Approach and finding} & \textbf{What this project takes} \\ \hline
Talebzadeh Bardsiri et al. \cite{talebzadeh} & Described failing streaks in 30.9M GitHub Actions runs. About three quarters of failing runs follow another failing run. No models. & Definition of a streak, and the gap filled here \\ \hline
Mishra et al. \cite{mishra} & Removed features that leak the outcome. On GitHub Actions the clean model reached 83.30\% accuracy, where 83.2\% of runs succeed. & Pre-run features only; accuracy sits near the base rate \\ \hline
Hong et al. \cite{hong} & Data analysis and developer survey at Atlassian. The repository was the main factor in build failures. & Why to test on unseen repositories \\ \hline
Li et al. \cite{li} & GHA-BFP: four feature categories on GitHub Actions. Random forest was best, with all metrics above 75\%. & Random forest as the baseline \\ \hline
Saidani et al. \cite{saidani} & LSTM on past build outcomes, 91,330 Travis CI builds. It beat standard classifiers in cross-project tests. & Held-out repositories as a test \\ \hline
Chen et al. \cite{chen} & BuildFast: features from related past builds, tested chronologically on 20 projects. F1 on failed builds rose 47.5\%. & History features and chronological testing \\ \hline
Jin and Servant \cite{jin} & Predicted the first failure of a sequence separately from later ones on Travis CI, saving a median 30\% of builds. & Onset as the prediction target \\ \hline
\end{tabularx}}
```

**Comparison and gaps:** Four of the seven studies predict the outcome of every run. Only Jin and Servant predict the start of a failure sequence, and they did so on Travis CI. Because most failing runs follow another failing run, an every-run model can score well by repeating the last outcome, and the clean accuracy in Mishra et al. sits at the share of runs that succeed. No study reviewed predicts when a failing streak starts on GitHub Actions, where the one streak study is descriptive. This project addresses both gaps.

# Dataset description

**Source:** "An empirical dataset combining repository metrics and pipeline workflows for predictive software analytics" (Sanusi and Faruna, Data in Brief, August 2026) \cite{sanusi}, one CSV file on Mendeley Data with 303,079 rows and 38 columns.

```{=latex}
\noindent\begin{minipage}{\textwidth}
The counts below were computed from that file for this proposal.\par\vspace{4pt}
{\renewcommand{\arraystretch}{1.25}
\noindent\begin{tabularx}{\textwidth}{|*{7}{>{\raggedright\arraybackslash}X|}}
\hline
\textbf{Usable runs} & \textbf{Period} & \textbf{Repositories} & \textbf{Workflows} & \textbf{Pass/fail runs} & \textbf{Failed runs} & \textbf{Onsets} \\ \hline
189,463 & Feb 2025 to Apr 2026 & 32 & 384 & 145,839 & 8,671 (5.9\%) & 3,786 (2.8\%) \\ \hline
\end{tabularx}}
\end{minipage}
```

**Features and target:** Usable runs are the GitHub Actions runs that carry a workflow identifier. Model inputs are the commit metrics (additions, deletions, churn, files modified, message length, merge flag, time since last commit) and the trigger (event, branch, attempt). Post-run columns such as duration, and personal data, are excluded. The target is 1 when a run that follows a passing run fails. Skipped and cancelled runs are removed.

**First look:** Streaks are short: 68% of the 3,829 failing streaks are a single run. The onset rate is 4.4% for pushes and 4.6% for pull requests, against 0.7% for scheduled runs, and 14% of onsets fall on an unchanged commit.

**Challenges:** After a failed run, the next run fails 56.1% of the time, but after a passing run only 2.8% of the time, so onsets are rare and the classes are heavily imbalanced. Onset rates run from 0% to 23.6% across repositories, so repository identity can stand in for real signals. Code churn is skewed and will be log-transformed.

![Onset rate for the 27 repositories with at least 500 eligible runs. The dashed line is the overall rate.](figures/fig4_onset_by_repo.png){width=70%}

**Why it fits:** It is recent, public and tabular, its authors report no predictive models, and its workflow identifiers and timestamps let runs be ordered into streaks.

# Project direction

**What this project adds**

- **Target:** onset prediction has only been done on Travis CI, which GitHub Actions displaced as the dominant CI service within 18 months of its release \cite{golzadeh}. Moving the target there is the main contribution.
- **Honest baselines:** onsets are scored against the repeat-the-last-outcome rule, using precision, recall and F1 rather than accuracy.
- **Transfer:** the repository was the strongest factor in earlier work, so held-out repositories test whether the model learned the change or the project.

**Plan**

1. **Baseline:** a rule that repeats the last outcome, and a random forest, both on every-run prediction.
2. **Onset task:** keep only runs that follow a passing run, and predict whether they fail.
3. **Improvement:** add history features, such as the workflow's recent failure rate computed only from earlier runs of the same workflow, and train regularised, class-weighted logistic regression with gradient descent.
4. **Evaluation:** chronological splits and grouped k-fold cross-validation with repositories held out, reporting precision, recall, F1 and the precision-recall curve, not accuracy.

**Limitations**

- **Outside causes:** some streaks start with no code change, which commit metrics cannot predict. Results will be reported separately for onsets that follow a new commit.
- **Feature set:** the dataset has no build logs or changed file types, which earlier studies found useful.
- **Generality:** the data covers 32 public open-source repositories, some with few runs.

**Hypothesis:** Most every-run accuracy comes from repeating the last outcome. Commit and history features add real but modest skill on onsets, which weakens on repositories held out of training.

```{=latex}
\pagebreak
\raggedbottom\setlength{\parskip}{3pt}
```

# Proposed Methodology

## (a) Proposed approach

Runs are ordered within each workflow, and skipped and cancelled runs are removed. A run whose predecessor passed is eligible. If an eligible run fails, the target is 1. That gives 3,786 positives among 136,831 eligible runs, a prevalence of 2.8%.

![Eight real runs of one curl/curl workflow \cite{sanusi}. Solid red runs are onsets, the prediction target. The hatched run follows a failure, so it is excluded.](figures/fig1_sequence.png){width=86%}

Conditioning on a passing predecessor removes the persistence signal by construction. Any performance that survives must come from the change itself or from longer-range history.

Features fall into four groups, three used as inputs and one excluded.

| Group | Features | Role |
|:-------------|:-------------------------------------------------------|:-------------|
| A. Change | additions, deletions, churn, files modified, message length, merge flag, parents, time since last commit, log(1+churn), churn per file, same-commit flag | Model input |
| B. Trigger | event (one-hot), default-branch indicator, run attempt | Model input |
| C. History | failure rate over the last 5, 10 and 20 runs, EWMA failure rate, runs and time since last failure, time since previous run, prior run count, prior repository onset rate | Model input, the proposed addition |
| D. Excluded | duration, updated_at, conclusion, status, names, emails, actor logins, message text, repository identity | Post-run (leaks the outcome \cite{mishra}), personal data, or a shortcut |

The prior repository onset rate uses only earlier runs of that repository, so it is known at prediction time. It can still act as a stand-in for repository identity, so one ablation removes it and measures what it carries.

Six configurations are evaluated: three reference rules and three learned models. Features are standardised on training statistics, because inputs range from a binary merge flag to five-figure churn. The threshold is selected by cross-validation, not left at 0.5, under two rules: maximum F1, and a fixed alert budget that flags the top 1% and 5% of runs.

| Model | Specification | Role |
|:---------------------------------|:------------------------------------------------------|:-------------------------|
| M0 – Always pass | Predicts pass for every run | Worth of accuracy here |
| M1 – Persistence | Repeats the previous outcome of the workflow | Shortcut removed |
| M2 – Prevalence | Flags runs at random at the training base rate | Precision-recall floor |
| M3 – Logistic regression, A, B | L2-regularised, class-weighted, batch gradient descent | Baseline without history |
| M4 – Random forest, A to C | Class-weighted, configuration from GHA-BFP \cite{li} | Is linear the limit? |
| M5 – Logistic regression, A to C | M3 plus history features and a tuned threshold | Proposed model |

## (b) Proposed improvement

The improvement targets the formulation and evaluation of the task, where the reviewed work is weakest. It makes four changes, and each one addresses a documented gap in that work.

| Change | Existing work | This project | Why it helps |
|:---------------------|:--------------------------|:------------------------|:------------------------|
| 1. Retargeting | Most studies predict every run, where persistence scores well \cite{talebzadeh}. The one onset study used Travis CI \cite{jin}. | Predicts only the first failure after a pass, per workflow, on GitHub Actions. | Removes persistence, which is 94.8% accurate and finds no onsets. A streak starts in one workflow while the others stay green. |
| 2. Leakage-safe history | History helps \cite{chen} but invites temporal leakage \cite{mishra}. | History uses only earlier runs of the same workflow, guarded by two tests. | No gain can come from the future. |
| 3. Honest evaluation | Accuracy, which sits at the success rate: 83.30% against 83.2% \cite{mishra}. | Average precision over a prevalence floor, against persistence, on later periods and unseen repositories. | At 97.2% negatives, accuracy rewards predicting nothing. |
| 4. Decomposition | Not reported. | Onsets on an unchanged commit (14%) are reported separately. | Measures what history alone contributes. |

**Scope of the claims:** The contribution is a new prediction target and an evaluation protocol for GitHub Actions, tested with standard learners, so any gain traces to the formulation and not to model complexity. The results cover the 32 repositories and fourteen months in the dataset, and Protocol B measures how far they transfer.

## (c) Research hypothesis

Each hypothesis has a criterion that can be checked against the output. H1 to H3 test the approach, and H4 and H5 test its boundaries.

|    | Hypothesis | Criterion for support |
|:---|:-----------------------------------|:-----------------------------------------------|
| H1 | Every-run performance is dominated by persistence | A learned every-run model beats persistence accuracy by under 2 points, while persistence recalls no onsets |
| H2 | Onsets are predictable above the base rate | Average precision on the chronological test exceeds twice the test-set prevalence, with a bootstrap interval excluding that prevalence |
| H3 | History features add signal beyond change and trigger features | Adding group C lifts average precision by at least 20% in relative terms |
| H4 | Performance degrades on unseen repositories | Mean average precision under Protocol B is at least 25% lower, relative, than under Protocol A |
| H5 | Unchanged-commit onsets are near-unpredictable | On the same-commit subgroup, average precision is not significantly above prevalence |

## (d) Experimental design

**(i) Preparation:** Runs are ordered within each workflow by start time, with the run number breaking ties. Two integrity checks run first: the streak statistics must reproduce the dataset description, and no eligible row can have a predecessor with a later start time.

**(ii) Training:** M3 and M5 minimise class-weighted cross-entropy with an L2 penalty, by batch gradient descent. Class weights are inversely proportional to frequency, so onsets carry as much of the loss as the rest. The loss is convex, so gradient descent reaches the global optimum with a small enough step. The learning rate starts at 0.1 and decays after the loss stalls. Training stops at a relative loss change below 10\textsuperscript{−6} or after 5,000 iterations. Lambda is selected by cross-validation over a logarithmic grid from 10\textsuperscript{−4} to 10\textsuperscript{2}. The coefficients are checked against a library solver.

**(iii) Splitting:** Two protocols answer two questions and are reported separately. Protocol A is chronological. The final 15% of runs is held out and used once, for testing. Lambda and the threshold are tuned by five-fold forward-chaining cross-validation over the first 85%. Each fold trains on earlier runs and validates on the slice that follows. Protocol B is a grouped five-fold cross-validation with the repository as the group. Each fold holds out about six repositories entirely, and time order is kept inside each fold. Inside each fold, lambda and the threshold are tuned on the training repositories only, so held-out repositories never influence tuning. Neither protocol shuffles, because a shuffled split leaks future runs into training. Protocol A asks whether the model works tomorrow on a known repository. Protocol B asks whether it transfers to one never seen.

**(iv) Metrics and comparison:** Average precision is primary, because precision-recall curves are more informative than ROC curves under heavy class imbalance \cite{davis,saito}. The prevalence of 0.028 is drawn on every plot as the floor. Precision at the fixed alert budget, precision, recall and F1 at the tuned threshold, and a calibration curve are also reported. The baselines are M0 to M4 from Section (a). Point estimates carry 95% bootstrap intervals from 1,000 resamples. Each model is compared with each baseline per repository by a Wilcoxon signed-rank test, so correlated runs are not treated as independent. A Holm correction covers the five hypotheses.

**(v) Ablations:** Six ablations vary the feature groups (with and without the prior repository onset rate), the history window (5, 10, 20 runs), class weighting, the threshold rule, the minimum history (0, 5, 10 runs), and the same-commit subgroup.

## (e) Implementation plan

![The eight steps, in order. The evaluation code and leakage tests come before any model.](figures/fig5_plan.png){width=76%}

**Tools:** Python with pandas and numpy, scikit-learn for the random forest, metrics and splitters, and matplotlib. The logistic regression and its optimiser are written in numpy. History features use shifted cumulative statistics in one sorted group-by pass, not row-wise loops.

**Anticipated challenges:**

- Temporal leakage invalidates results, so two tests guard it. Sampled history values must come from earlier runs of the same workflow, and permuting the target must drop performance to the prevalence baseline.
- Class imbalance is handled by class weights and threshold selection, not SMOTE, which fabricates commits and mixes examples across time.
- Repositories differ, with onset rates from 0% to 23.6%, so results are also reported per repository.

```{=latex}
{\small
\begin{thebibliography}{99}
\setlength{\itemsep}{0pt}
\bibitem{talebzadeh} A. Talebzadeh Bardsiri, T. Mens, A. Decan, T. Degueule, and J.-R. Falleri, ``Stuck on red? Understanding GitHub Actions failing streaks,'' arXiv:2610.41863, 2026.
\bibitem{mishra} L. N. Mishra, A. Rangari, S. Nagrare, and S. K. Nayak, ``A taxonomy for detecting and preventing temporal data leakage in machine learning-based build prediction: A dual-platform empirical validation,'' \emph{PLOS ONE}, vol. 21, no. 5, Art. no. e0340167, 2026.
\bibitem{hong} Y. Hong, C. Tantithamthavorn, J. Pasuksmit, et al., ``Practitioners' challenges and perceptions of CI build failure predictions at Atlassian,'' arXiv:2402.09651, 2024.
\bibitem{li} J. Li, Y. Zhang, T. Wang, and Y. Wu, ``GHA-BFP: Framework for automated build failure prediction in GitHub Actions,'' in \emph{Proc. APSEC}, 2024.
\bibitem{saidani} I. Saidani, A. Ouni, and M. W. Mkaouer, ``Improving the prediction of continuous integration build failures using deep learning,'' \emph{Automated Software Engineering}, 2022.
\bibitem{chen} B. Chen, L. Chen, C. Zhang, and X. Peng, ``BuildFast: History-aware build outcome prediction for fast feedback and reduced cost in continuous integration,'' in \emph{Proc. ASE}, 2020.
\bibitem{jin} X. Jin and F. Servant, ``A cost-efficient approach to building in continuous integration,'' in \emph{Proc. ICSE}, 2020.
\bibitem{sanusi} F. A. Sanusi and J. O. Faruna, ``An empirical dataset combining repository metrics and pipeline workflows for predictive software analytics,'' \emph{Data in Brief}, vol. 68, Art. no. 113128, 2026.
\bibitem{golzadeh} M. Golzadeh, A. Decan, and T. Mens, ``On the rise and fall of CI services in GitHub,'' in \emph{Proc. SANER}, 2022.
\bibitem{davis} J. Davis and M. Goadrich, ``The relationship between precision-recall and ROC curves,'' in \emph{Proc. ICML}, 2006.
\bibitem{saito} T. Saito and M. Rehmsmeier, ``The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,'' \emph{PLOS ONE}, vol. 10, no. 3, Art. no. e0118432, 2015.
\end{thebibliography}
}
```
