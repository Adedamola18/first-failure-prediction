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
  - \usepackage{booktabs}
  - \renewcommand{\bottomfraction}{0.5}
  - \renewcommand{\textfraction}{0.1}
  - \renewcommand{\topfraction}{0.8}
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
{\large COMP-5011 Machine Learning \& Neural Networks, Final Report}\\[2pt]
{\large Damola Olutoke | 1348610}
\end{flushleft}
\raggedbottom\setlength{\parskip}{5pt}
\makeatletter\def\@listi{\leftmargin\leftmargini\topsep 2pt\partopsep 0pt\parsep 0pt\itemsep 1pt}\let\@listI\@listi\@listi\makeatother
```

# 1 INTRODUCTION

## 1.1 Problem Definition

In continuous integration (CI), every code change starts a workflow that builds and tests the project. On GitHub Actions, failures arrive in streaks. Once a workflow fails, it often keeps failing until someone fixes it. This project predicted the onset of a failing streak: the first failed run after a passing run in the same workflow. The prediction used only information that is known before the run starts. The task was framed as supervised binary classification with a rare positive class.

![Eight real consecutive runs of one curl/curl workflow \cite{sanusi}. Solid red runs are onsets, the prediction target. The hatched run follows a failure, so it is not a target.](figures/fig1_sequence.png){width=86%}

## 1.2 Motivation

The onset is the failure worth predicting. The later failures in a streak are already visible to the team, because the build is red. A warning before the first failure lets a developer review the change, run extra tests or hold the merge. This matters more as AI coding agents push more changes, because each run gets less human attention.

The onset is also an honest target. On this data, after a failed run the next run fails 56.1% of the time, but after a passing run only 2.8% of the time. A rule that repeats the last outcome is therefore 94.8% accurate on every run, yet it never predicts a single onset. A model that predicts every run can look strong by learning that rule.

## 1.3 Research Questions

The project answered three research questions.

1. How much of every-run accuracy comes from repeating the last outcome?
2. Can onsets be predicted from pre-run information better than chance?
3. Does that skill hold on projects that the model has never seen, and on later runs?

## 1.4 Contributions

1. A per-workflow first-failure target on GitHub Actions, which removes the persistence shortcut by construction.
2. A set of 31 features whose history part uses only runs that had finished, protected by automated leakage tests.
3. A multilayer perceptron (MLP) written by hand in NumPy, with backpropagation verified by a gradient check.
4. An evaluation by grouped cross-validation over the whole dataset, with statistical tests per project, against tree ensembles, the logistic regression of the proposal and a two-feature version of the closest earlier approach.
5. An error analysis, a tested calibration step and a seed-stability check for the network.

# 2 LITERATURE REVIEW

Table 1 compares the seven studies that shaped this project.

```{=latex}
\begin{table}[!htb]\centering{\renewcommand{\arraystretch}{1.25}\small
\caption{Related work, compared by approach and limitation.}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}p{3.1cm}|>{\raggedright\arraybackslash}X|>{\raggedright\arraybackslash}p{3.5cm}|}
\hline
\textbf{Study} & \textbf{Approach and main finding} & \textbf{Limitation for this problem} \\ \hline
Jin and Servant \cite{jin} & SmartBuildSkip, Travis CI. A random forest on change features predicts the first failure of a sequence separately from later ones, so that builds can be skipped. It saved a median 30\% of builds. & Travis CI only. No past outcomes as features. Random folds mix later builds into training. \\ \hline
Talebzadeh Bardsiri et al. \cite{talebzadeh} & Described failing streaks in 30.9M GitHub Actions runs. About three quarters of failing runs follow another failing run. & Descriptive only, no predictive model. \\ \hline
Mishra et al. \cite{mishra} & Removed features that leak the outcome. On GitHub Actions the clean model reached 83.30\% accuracy, where 83.2\% of runs succeed. & Every-run target. Accuracy sits at the base rate. \\ \hline
Li et al. \cite{li} & GHA-BFP: four feature categories on GitHub Actions. A random forest was best, with all metrics above 75\%. & Every-run target, where persistence scores well. \\ \hline
Saidani et al. \cite{saidani} & An LSTM on past build outcomes, 91,330 Travis CI builds. It beat standard classifiers in cross-project tests. & Every-run target. Travis CI. \\ \hline
Chen et al. \cite{chen} & BuildFast: history features from related past builds, tested in time order on 20 projects. F1 on failed builds rose 47.5\%. & Every-run target. Java projects only. \\ \hline
Hong et al. \cite{hong} & Data analysis and a developer survey at Atlassian. The repository was the main factor in build failures. & No model. Shows why unseen projects matter. \\ \hline
\end{tabularx}}\end{table}
```

Four of the seven studies predict the outcome of every run \cite{mishra,li,saidani,chen}. Most failing runs follow another failing run \cite{talebzadeh}, so an every-run model can score well by repeating the last outcome. Sun et al. found that such a repeat-the-last-outcome baseline was surprisingly competitive with dedicated build predictors \cite{raven}. The clean accuracy in Mishra et al. sits at the share of runs that succeed, which shows the same effect. History features help \cite{chen,saidani}. But a history feature that uses outcomes not yet known causes temporal leakage \cite{mishra,kaufman}.

Jin and Servant \cite{jin} are the closest work and the motivation for this project. Their work and its successors \cite{precisebuildskip,hybridcisave} are the reviewed studies that predict the first failure. They did it on Travis CI, which GitHub Actions replaced as the dominant CI service on GitHub within 18 months of its release \cite{golzadeh}. Their tool skips builds, so past outcomes are often unknown, and they leave them out. Their random folds also let later builds train the model. Hong et al. \cite{hong} found that the repository drives failures. A model can therefore learn the project instead of the change, and only a test on unseen projects shows which one it learned.

Tree ensembles such as random forests \cite{breiman} and gradient-boosted trees \cite{xgboost} are strong on tabular data. They often match or beat neural networks there \cite{grinsztajn}. A fair study of a neural network on this task must therefore compare it with both kinds of trees and with a linear model, not only with simple baselines.

No reviewed study predicts when a failing streak starts on GitHub Actions. This project filled that gap, and it tested the result on projects that the model never saw.

# 3 METHODOLOGY

## 3.1 Target and Data Preparation

Runs were ordered within each workflow by creation time, with the run number breaking ties. Skipped and cancelled runs were removed, because they have no pass or fail result. A run whose previous run in the same workflow passed was eligible. If an eligible run failed, its target was 1. Conditioning on a passing predecessor removed the persistence signal by construction. Any skill that remained had to come from the change, the trigger or the longer-range history.

## 3.2 Features

The model used 31 features in three groups (Table 2). Every feature was known at the creation time of the run.

```{=latex}
\begin{table}[!htb]\centering{\renewcommand{\arraystretch}{1.2}\small
\caption{The 31 input features.}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}p{2.6cm}|>{\raggedright\arraybackslash}X|}
\hline
\textbf{Group} & \textbf{Features} \\ \hline
A. Change (9) & log additions, log deletions, log churn, log files changed, log churn per file, log message length, merge flag, log time since the last commit, same commit as the previous run \\ \hline
B. Trigger (10) & main branch, and the event as one-hot: push, pull request, schedule, status, dynamic, issue comment, workflow run, issues, other \\ \hline
C. History (12) & failure rate over the last 5, 10 and 20 finished runs, exponentially weighted failure average (EWMA, $\alpha = 0.3$), log runs and log hours since the last failure, never failed, log hours since the previous run, previous run finished, log count of finished runs, the project's earlier first-failure rate and log count of its earlier eligible runs \\ \hline
\end{tabularx}}\end{table}
```

The history group was the main addition. It used only runs of the same workflow that had finished before the current run was created. In 35,764 eligible runs (26%), the previous run was still going at that moment, so its result was not yet known. Those runs stayed in the data, and their history skipped the unfinished run. The two project-level features used only first-failure labels that were known before creation. Count and size features were log-transformed, because churn and gaps are heavily skewed. All features were standardised with the mean and standard deviation of the training part only. Post-run columns, such as duration and conclusion, personal data and the repository identity were never inputs.

## 3.3 The Neural Network

The main model (M6) was an MLP written by hand in NumPy. The 31 standardised features passed through two hidden ReLU layers, and one sigmoid output gave the probability of a first failure:

$$p = \sigma\big(\mathrm{ReLU}(\mathrm{ReLU}(x W_1 + b_1)\, W_2 + b_2)\, W_3 + b_3\big),$$

with $x$ a run's features as a row vector. Training minimised the class-weighted cross-entropy with an L2 penalty on the weights:

$$J(W) = \frac{1}{n}\sum_{i=1}^{n} c_i\big[-y_i \log p_i - (1-y_i)\log(1-p_i)\big] + \frac{\lambda}{2}\sum_{\ell}\lVert W_\ell\rVert_F^2 .$$

The class weight was $c_i = n / (2 n_{y_i})$, computed once on each training set, so all first failures together carried as much of the loss as all passing runs together. For a sigmoid output with cross-entropy, the error signal at the output reduces to $\delta_3 = c \odot (p - y)/n$. Backpropagation \cite{rumelhart} then passed it back through each layer: $\partial J/\partial W_\ell = a_{\ell-1}^{\top}\delta_\ell + \lambda W_\ell$ and $\delta_{\ell-1} = (\delta_\ell W_\ell^{\top}) \odot \mathbb{1}[z_{\ell-1} > 0]$. Here $a$ is a layer's output, and the last factor is the slope of ReLU. Mini-batch gradient descent with Adam steps \cite{kingma} updated the weights on batches of 512 runs, after He initialisation \cite{he}. Adam used $\alpha = 0.001$, $\beta_1 = 0.9$ and $\beta_2 = 0.999$. Because the loss is not convex, the final scores averaged three training runs with different random seeds. The layer sizes, $\lambda$ and the number of epochs were chosen by nested cross-validation (Section 4.3).

## 3.4 Contribution Relative to Existing Work

The contribution was the formulation and evaluation of the task, tested with a hand-written network against strong tree models (Table 3).

```{=latex}
\begin{table}[!htb]\centering{\renewcommand{\arraystretch}{1.2}\small
\caption{What this project changed relative to earlier work.}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}p{2.6cm}|>{\raggedright\arraybackslash}X|>{\raggedright\arraybackslash}X|}
\hline
\textbf{Change} & \textbf{Existing work} & \textbf{This project} \\ \hline
Target & Every run \cite{mishra,li,saidani,chen}. Jin and Servant's onset work used Travis CI \cite{jin}. & The first failure after a pass, per workflow, on GitHub Actions. \\ \hline
History & Useful \cite{chen}, but prone to temporal leakage \cite{mishra}. Left out by Jin and Servant. & Built only from finished runs of the same workflow, with automated leak tests. \\ \hline
Evaluation & Accuracy, random folds. & Average precision, nested cross-validation over all runs with whole projects held out, two time checks, and the persistence rule as a baseline. \\ \hline
Model & Random forests \cite{jin,li}, an LSTM \cite{saidani}. & A hand-written MLP, compared with a random forest, XGBoost and a logistic regression on the same folds. \\ \hline
Decomposition & Not reported. & Onsets on an unchanged commit (14\%) were scored separately. \\ \hline
\end{tabularx}}\end{table}
```

## 3.5 Research Hypotheses

Each hypothesis had a criterion that was fixed before the experiments (Table 4). H1 to H3 tested the approach, and H4 and H5 tested its limits.

```{=latex}
\begin{table}[!htb]\centering\small\renewcommand{\arraystretch}{1.15}
\caption{Hypotheses and their criteria, fixed before the experiments.}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.043\linewidth}>{\raggedright\arraybackslash}p{0.385\linewidth}>{\raggedright\arraybackslash}p{0.513\linewidth}}
\toprule
 & Hypothesis & Criterion for support \\
\midrule
H1 & Every-run accuracy comes from persistence & A learned every-run model beats persistence accuracy by under 2 points, while persistence catches no onsets \\
H2 & Onsets are predictable above the base rate & Average precision exceeds twice the prevalence, and its bootstrap interval excludes the prevalence \\
H3 & History adds signal beyond change and trigger & Adding group C lifts average precision by at least 20\%, relative \\
H4 & Performance drops on unseen projects & Lift over random on unseen projects is at least 25\% lower than on later runs of known projects \\
H5 & Unchanged-commit onsets stay hard & On the same-commit subgroup, the interval of average precision includes the prevalence \\
\bottomrule
\end{tabular}
\end{table}
```

## 3.6 Changes from the Proposal

The study followed the proposal in its target, features, metrics, statistical tests and hypotheses. The main change was the model. Feedback on the proposed methodology recommended a more critical approach than logistic regression, and a neural network fitted that best. The hand-written MLP of Section 3.3 therefore became the main model, verified by a gradient check because its loss is not convex. The proposed logistic regression stayed as baseline M7, and XGBoost joined the random forest as a second tree model.

The evaluation followed the instruction to use cross-validation across the whole dataset, with no train/test split at any stage. The two proposed protocols became one grouped five-fold cross-validation over all runs, with forward-chaining folds kept as time checks. H2 and H4 were restated for this design. Data preparation also closed three leaks found during implementation (Section 4.1).

![The whole approach. Leak checks and features came first. Every model was then tuned and scored inside the same grouped cross-validation. Each run was tested once, by a model that never saw its project.](figures/fig_flow.png){width=82%}

# 4 EXPERIMENTAL SETUP

## 4.1 Dataset Preparation

The data comes from Sanusi and Faruna \cite{sanusi}: one CSV file on Mendeley Data with 303,079 rows and 38 columns. It covers 32 open-source projects and 384 workflows from February 2025 to April 2026.

```{=latex}
\begin{figure}[H]\centering
\includegraphics[width=0.65\textwidth]{figures/fig3_onset_by_repo.png}
\caption{First-failure rate for the 27 projects with at least 500 eligible runs. The dashed line is the overall rate.}
\end{figure}
```

Of the 303,079 rows, 189,463 had a workflow run. The other 113,616 rows were commit-level CI records without a workflow identifier, so they cannot be placed in a run sequence. Removing skipped, cancelled and other unfinished runs left 145,839 runs that passed or failed. Then the 384 first runs of each workflow and the 8,624 runs that followed a failure were removed. That left 136,831 eligible runs, of which 3,786 were first failures (2.77%).

Streaks are short: 68% of the 3,829 failing streaks are a single run. Of these streaks, 43 began at a workflow's first run, which has no predecessor, so 3,786 began with an eligible first failure. The onset rate is 4.4% for pushes and 4.6% for pull requests, against 0.7% for scheduled runs. Across the projects with at least 500 eligible runs, it ranges from 0% to 23.6% (Deno, Figure 3). OpenCV, with 200 runs, reaches 32.5%.

Three leakage traps were found and fixed before any model was trained. First, a rerun keeps its creation time but gets a new start time. Ordering by start time gave 3,784 onsets, and ordering by creation time reproduced the 3,786 of the dataset description. Second, history used finished runs only (Section 3.2). Third, the run attempt column is the final attempt number, set after reruns that follow failures. Reruns have a first-failure rate of 8.1% against 2.7%, so the column partly contained the answer and was excluded. Automated tests rebuilt the history features by brute force, and checked that flipping later outcomes never changed earlier rows.

## 4.2 Models

Table 5 lists the eight models. M0 to M2 set floors, and M3 isolates the history features. M4 and M5 are the strong tree models that the network had to match.

```{=latex}
\begin{table}[!htb]\centering\small\renewcommand{\arraystretch}{1.15}
\caption{The models compared in the experiments.}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.256\linewidth}>{\raggedright\arraybackslash}p{0.484\linewidth}>{\raggedright\arraybackslash}p{0.201\linewidth}}
\toprule
Model & Specification & Role \\
\midrule
M0 Always pass & The same score for every run & Floor for ranking \\
M1 Copy the last result & If the latest known outcome failed, it flags the run & The persistence shortcut \\
M2 Random guess & Random scores & Precision floor \\
M3 Network, no history & M6 on groups A and B only & What history adds \\
M4 Random forest \cite{breiman} & 300 trees, class-balanced, all 31 features & Bagging ensemble \\
M5 XGBoost \cite{xgboost} & Gradient-boosted trees, class weights as sample weights & Boosting ensemble \\
M6 Neural network & The MLP of Section 3.3, all 31 features & Main model \\
M7 Logistic regression & Class-weighted, L2 penalty, full-batch gradient descent, all 31 features & Linear baseline \\
\bottomrule
\end{tabular}
\end{table}
```

A two-feature version of the Jin and Servant predictor \cite{jin} was also scored. It was a random forest with a 20:1 class weight on changed lines and changed files, the two of their four features that this dataset has, without their skipping rules. Its threshold was chosen inside each fold, as for the other models.

## 4.3 Evaluation Procedure

No separate hold-out set was used. Every model was scored by 5-fold cross-validation over all 136,831 eligible runs, grouped by project. Each fold held out about six whole projects and trained on the other 26 or so. After five folds, every run was tested exactly once, by a model that never saw its project. Runs were never shuffled across projects, because a shuffled split puts the same project in training and testing and inflates the score.

The tuning was nested. Inside each outer fold, a 3-fold cross-validation grouped by project, on the training projects only, chose each model's settings by mean average precision. The alarm threshold was the one with the highest F1 on the pooled inner validation scores. The held-out projects played no part in any choice. For the networks (M3 and M6), the search covered two layer sizes, (32, 16) and (64, 32). It also covered $\lambda$ of 0.001, 0.01, 0.05, 0.1 or 0.5, and 2, 5, 10 or 20 epochs. For the random forest, it covered a minimum leaf size of 5, 20 or 50. For XGBoost, it covered a depth of 3 or 6 and 200 or 400 trees, with a learning rate of 0.05. For the logistic regression, it covered the seven values of $\lambda$ from $10^{-4}$ to $10^{2}$ of the proposal.

Two time checks, each a 5-fold forward-chaining cross-validation, tested later runs. The first cut each project's runs into time blocks and tested each block with a model trained on the earlier blocks. It is the reference for H4. The second cut the whole timeline into blocks.

Three further steps used the same outer folds. First, Platt scaling \cite{platt} fitted a one-feature logistic regression on the logit of the pooled inner validation scores and applied it to the outer fold. The calibration therefore never saw the held-out projects either. Second, the network of each fold was retrained with five seeds, and each seed was scored on its own. Third, the error analysis retrained the network of each fold with its original seeds, which reproduced its scores exactly. Each feature, and each feature group as a block, was then shuffled across the test runs three times per fold. The drop in AP showed how much the network relied on that input. The out-of-fold scores were also broken down by trigger, commit, history length and project size.

## 4.4 Metrics and Statistics

Average precision (AP) was the primary metric, because precision-recall curves are more informative than ROC curves under heavy class imbalance \cite{davis,saito}. It was reported per fold and pooled over all runs, with its lift over random, AP divided by the prevalence. The secondary metrics were precision, recall and F1 at the tuned threshold, and precision at fixed alert budgets: the top 1% and 5% of runs by score. Pooled AP, precision and recall carried 95% intervals from 1,000 bootstrap resamples of whole projects. Calibration was measured by the Brier score and by the expected calibration error over ten equal-count bins of the score. The alarm load was counted per week. Models were compared project by project with the Wilcoxon signed-rank test \cite{wilcoxon}, with a Holm correction for multiple comparisons \cite{holm}.

## 4.5 Implementation Details

The code was written in Python 3.14 with NumPy, pandas, scikit-learn, XGBoost 3.4.1, SciPy and matplotlib. The network, its backpropagation, the training loop and the logistic regression were written by hand. A gradient check compared the backpropagation gradient with centred finite differences, $(J(w+h) - J(w-h))/2h$, on random weights. Thirty-seven automated tests covered the data, the features, the splits, the metrics, the models and the calibration. All random seeds were fixed, and a rerun reproduced every score exactly. One script, `run_all.sh`, rebuilds every number in this report, and the code README explains it.

# 5 RESULTS AND DISCUSSION

## 5.1 Main Results

Table 6 gives the cross-validation results over all 136,831 runs. A random guess scores 0.028.

```{=latex}
\begin{table}[!htb]\centering{\renewcommand{\arraystretch}{1.2}\small
\caption{Grouped 5-fold cross-validation over all runs. Precision, recall and F1 use the threshold chosen inside each fold.}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}X|r|r|r|r|r|r|r|r|}
\hline
\textbf{Model} & \textbf{Mean AP} & \textbf{Lift} & \textbf{Pooled AP [95\% CI]} & \textbf{Top 1\%} & \textbf{Top 5\%} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} \\ \hline
M0 Always pass & 0.028 & 1.0 & 0.028 & n/a & n/a & n/a & n/a & n/a \\ \hline
M1 Copy the last result & 0.053 & 1.9 & 0.054 [0.028, 0.080] & n/a & n/a & n/a & n/a & n/a \\ \hline
M2 Random guess & 0.028 & 1.0 & 0.028 [0.018, 0.041] & 2.5\% & 2.8\% & n/a & n/a & n/a \\ \hline
Jin and Servant, two features & 0.028 & 1.0 & 0.027 [0.017, 0.040] & 3.7\% & 2.5\% & 2.8\% & 91.7\% & 0.054 \\ \hline
M3 Network, no history & 0.041 & 1.5 & 0.038 [0.025, 0.057] & 4.1\% & 3.8\% & 4.0\% & 64.0\% & 0.076 \\ \hline
M4 Random forest & 0.235 & 9.1 & 0.246 [0.152, 0.329] & 40.4\% & 25.0\% & 27.0\% & 41.5\% & 0.327 \\ \hline
M5 XGBoost & 0.230 & 8.8 & 0.241 [0.153, 0.311] & 40.1\% & 24.6\% & 24.2\% & 45.0\% & 0.314 \\ \hline
M7 Logistic regression & 0.228 & 8.6 & 0.246 [0.151, 0.316] & 42.7\% & 24.6\% & 29.3\% & 34.5\% & 0.317 \\ \hline
\textbf{M6 Neural network} & \textbf{0.235} & \textbf{8.8} & \textbf{0.247 [0.151, 0.317]} & \textbf{40.9\%} & \textbf{25.2\%} & \textbf{27.8\%} & \textbf{39.1\%} & \textbf{0.325} \\ \hline
\end{tabularx}}\end{table}
```

Mean AP is the average over the five folds, and lift is the mean ratio of AP to the fold's prevalence. M0 and M1 give tied scores, so their top 1% and 5% depend on row order and are not reported.

The Jin and Servant approach motivated this project. Against it, all history-based models were about 8 to 9 times better than random, while the two-feature version of their predictor was at random. Its best threshold flagged 91% of all runs, and only 2.8% of its alarms were real first failures, the base rate itself.

Of the network's alarms, 27.8% [21.0%, 31.4%] were real first failures, against 29.3% for the logistic regression, 27.0% for the random forest and 2.8% for a random guess. The intervals of the four history-based models overlapped. The network caught 39.1% [22.6%, 54.3%] of all first failures, 1,482 of 3,786. The wide recall interval shows that recall depended strongly on which projects were held out. In the top 1% of runs by score, 40.9% were real first failures, against 42.7% for the logistic regression.

For a team, the number of alarms matters as much as their precision. The data covers 58.7 weeks. At its threshold, the network raised 5,325 alarms, about 91 per week over all 32 projects, or a median of 2.6 per project per week. The top 1% budget gave about 23 alarms per week, and 41% of them were real first failures. Busy projects carried most of the load, for example about 92 alarms per week for DuckDB.

The fold results varied with the held-out projects. Fold 3, the weakest at 0.115 for the network, held out projects with only 341 first failures and a prevalence of 1.25%. The network still reached 9 times random there. All history-based models moved together across folds, so the held-out projects, not the model, drove most of the variation.

```{=latex}
\begin{figure}[!htb]
\begin{minipage}[b]{0.48\textwidth}\centering
\includegraphics[width=\textwidth]{figures/cv_folds.png}
\captionof{figure}{Average precision per fold. Each fold held out about six projects. The black dash is random guessing for that fold.}
\end{minipage}\hfill
\begin{minipage}[b]{0.48\textwidth}\centering
\includegraphics[width=\textwidth]{figures/cv_pr.png}
\captionof{figure}{Precision-recall curves over all runs. The four history-based models overlap, far above the copy rule and the network without history.}
\end{minipage}
\end{figure}
```

## 5.2 Results per Project

The network beat random guessing in all 28 projects with at least five first failures, with a median lift of 5.3. The best project was systemd (AP 0.495), and the weakest lifts were OpenCV (1.2), Rust (1.8) and Deno (2.0). OpenCV and Deno have very high base rates, 32.5% and 23.6%, so random guessing is already strong there and the room above it is small. Four projects with fewer than five first failures were left out, because AP is unstable on so few positives.

```{=latex}
\begin{figure}[H]\centering
\includegraphics[width=0.8\textwidth]{figures/cv_per_repo_wide.png}
\caption{Average precision of the network per project, with the random-guess level of each project.}
\end{figure}
```

## 5.3 Network against Tree Models and Logistic Regression

The four history-based models finished within 0.007 in mean AP, from 0.228 to 0.235, and their pooled intervals overlapped almost completely. Two-sided Wilcoxon tests per project, with a Holm correction, compared the network with each of them. Against the random forest, the network was ahead in 12 of 28 projects, with a median difference of −0.008 (p = 0.53). Against XGBoost, it was ahead in only 7 of 28 projects, with a median difference of −0.007 (p = 0.021). Against the logistic regression, it was ahead in 14 of 28 projects, with a median difference below 0.001 (p = 0.90). XGBoost was therefore slightly but consistently better per project. The network was no better than the linear model of the proposal.

The gap between training and unseen projects differed more. The network scored 0.284 on its own training projects and 0.235 on unseen ones. The random forest dropped from 0.440 to 0.235, XGBoost from 0.303 to 0.230 and the logistic regression from 0.253 to 0.228. The deep trees of the random forest learned patterns of their training projects. Among the non-linear models, the network had the smallest gap. The inner search chose 5 or 10 epochs and $\lambda = 0.01$ in four of the five folds, with 0.001, the smallest value, in the other. No fold chose 20 epochs or a penalty above 0.01, so the stronger end of the grid did not hold the network back. Only the logistic regression had a smaller gap, because it can draw only a straight boundary. Neural networks rarely beat tree ensembles on tabular data \cite{grinsztajn}, and this study agrees.

## 5.4 Hypotheses and Research Questions

The first research question is answered by H1. Almost all every-run accuracy came from persistence: a learned model added only one point over the copy rule. The second is answered by H2 and H3. First failures were predictable at about 9 times random, and the workflow history made that possible. The third is answered by H4 and the time checks (Table 7). The skill held on unseen projects and on later runs, with a smaller loss than expected.

```{=latex}
\begin{table}[!htb]\centering\small\renewcommand{\arraystretch}{1.15}
\caption{Results for each hypothesis.}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.044\linewidth}>{\raggedright\arraybackslash}p{0.155\linewidth}>{\raggedright\arraybackslash}p{0.741\linewidth}}
\toprule
 & Result & Evidence \\
\midrule
H1 & Supported & Persistence was 94.8\% accurate on all 145,455 pass/fail runs and caught 0 of 3,786 onsets. A network trained on every run reached 95.8\% (+1.0 point) and caught 460. Always predicting pass reached 94.1\%. \\
H2 & Supported & Pooled AP 0.247 [0.151, 0.317] against a prevalence of 0.028, about 9 times higher. \\
H3 & Supported & AP rose from 0.041 without history to 0.235 with it (+478\%). The network with history won in 26 of 28 projects (p < 0.001). \\
H4 & Not supported & Lift was 8.8 on unseen projects and 10.1 on later runs of the same projects, a 13\% drop (16\% against the global time check). The drop was in the expected direction but below the 25\% criterion. \\
H5 & Not supported & On the 56,107 same-commit runs (546 onsets), AP was 0.165 [0.141, 0.197] against a prevalence of 0.0097, about 17 times higher. \\
\bottomrule
\end{tabular}
\end{table}
```

H4 and H5 were useful negative results. The model transferred to unseen projects better than expected: it lost only about an eighth of its lift. A likely reason is that the strongest features describe the workflow, not the project. Removing the project's earlier first-failure rate cost 0.002 in AP (Section 5.5), and shuffling it cost 0.011 (Section 5.6). Failures with no code change were not unpredictable either. Recent failures, for example from flaky tests, did not explain them: same-commit onsets had a median failure rate of 0.10 over the last 20 runs, against 0.20 for onsets on a new commit. Instead, 84% of them came from triggers that were neither a push nor a pull request, mostly workflow_run (30%), dynamic (28%) and schedule (16%), against 12% of new-commit onsets. Their lift of 17 also reflects their low base rate of 0.97%. Their AP of 0.165 was below the 0.260 on new commits.

## 5.5 Ablations

Each ablation changed one thing about the network, with its most often chosen settings. History carried almost all the signal. History alone (group C) reached a mean AP of 0.238, as high as all three groups (0.237). Change and trigger features together reached only 0.038. Removing the project's earlier first-failure rate cost little (0.235), so the model did not depend on a project shortcut. The 20-run failure-rate window helped most (0.236, against 0.213 with no window). Turning the class weights off changed almost nothing (0.239), because AP depends on the ranking, which the weights barely changed. Runs with at least 5 or 10 earlier finished runs reached an AP of 0.244 and 0.242. The cold start of a new workflow was therefore a weakness, which Section 5.6 measures.

```{=latex}
\begin{figure}[!htb]\centering
\includegraphics[width=0.4\textwidth]{figures/ablations.png}
\caption{Ablations of the network, each scored by the same grouped cross-validation. Bars are pooled AP with 95\% intervals from project resamples, and the text quotes the mean AP over folds. The orange mark is random guessing.}
\end{figure}
```

Two attempts did not help. Longer training never won the inner search: no fold chose 20 epochs, and three chose 5, because more epochs did not raise the validation score. The network without history also failed, with the same capacity as M6, so capacity alone does not replace the history signal.

## 5.6 Error Analysis

Figure 8(a) shows which inputs the network relied on. Shuffling the whole history group cut the mean AP by 0.203, almost all of the 0.235. Shuffling the trigger group cut it by 0.012, and the change group by almost nothing. Two features carried most of the history signal: the failure rate over the last 20 runs (0.088) and the number of runs since the last failure (0.039). Every other feature cost less than 0.012. Several history features overlap, so shuffling one leaves the others to carry much of the same information.

![Error analysis of the network. (a) Drop in AP when an input is shuffled in the test fold, mean over folds with the standard deviation. (b) Lift in each slice, against that slice's own base rate, with the number of first failures in brackets.](figures/error_analysis.png){width=80%}

```{=latex}
\begin{table}[!htb]\centering{\renewcommand{\arraystretch}{1.15}\small
\caption{The network by slice of runs. Recall uses the threshold chosen inside each fold.}
\noindent\begin{tabularx}{\textwidth}{|>{\raggedright\arraybackslash}X|r|r|r|r|r|r|r|}
\hline
\textbf{Slice} & \textbf{Runs} & \textbf{Onsets} & \textbf{Base rate} & \textbf{AP M6} & \textbf{AP M7} & \textbf{Lift M6} & \textbf{Recall M6} \\ \hline
Push & 38,096 & 1,690 & 4.4\% & 0.309 & 0.313 & 7.0 & 47.9\% \\ \hline
Pull request & 26,693 & 1,239 & 4.6\% & 0.160 & 0.170 & 3.5 & 29.1\% \\ \hline
Schedule & 21,298 & 141 & 0.7\% & 0.061 & 0.048 & 9.2 & 5.0\% \\ \hline
Other triggers & 50,744 & 716 & 1.4\% & 0.300 & 0.304 & 21.3 & 42.6\% \\ \hline
Same commit as previous run & 56,107 & 546 & 1.0\% & 0.165 & 0.163 & 17.0 & 27.8\% \\ \hline
New commit & 80,724 & 3,240 & 4.0\% & 0.260 & 0.259 & 6.5 & 41.0\% \\ \hline
Under 20 earlier runs & 6,133 & 250 & 4.1\% & 0.171 & 0.169 & 4.2 & 27.2\% \\ \hline
500 or more earlier runs & 70,831 & 1,403 & 2.0\% & 0.267 & 0.264 & 13.5 & 42.8\% \\ \hline
Workflow never failed before & 45,697 & 228 & 0.5\% & 0.034 & 0.034 & 6.8 & 0.0\% \\ \hline
Projects under 2,000 runs & 9,043 & 753 & 8.3\% & 0.388 & 0.380 & 4.7 & 74.2\% \\ \hline
Projects over 6,000 runs & 91,144 & 2,121 & 2.3\% & 0.210 & 0.200 & 9.0 & 30.0\% \\ \hline
Previous run finished at creation & 101,067 & 2,416 & 2.4\% & 0.227 & 0.222 & 9.5 & 33.3\% \\ \hline
Previous run still running & 35,764 & 1,370 & 3.8\% & 0.283 & 0.286 & 7.4 & 49.5\% \\ \hline
\end{tabularx}}\end{table}
```

Table 8 shows where the network worked. First failures on pull requests were harder than on pushes, with a recall of 29.1% against 47.9%. Scheduled runs had a high lift but few first failures, and the network caught only 7 of 141. Within the other triggers, dynamic events reached a lift of 15.3 and workflow\_run events 4.7. Workflows with fewer than 20 earlier runs gave a lift of 4.2, against 13.5 with 500 or more. Workflows that had never failed before held 228 first failures in 45,697 runs, and the network flagged none of them. Small projects with high base rates, such as Deno and OpenCV, received a large share of the alarms, and the network caught 74.2% of their first failures. A live system cannot confirm that a run is eligible while its previous run is still going. On runs whose previous run had finished, the network still reached a lift of 9.5, so its skill did not depend on those cases. The logistic regression matched the network in almost every slice.

The missed first failures differed from the caught ones mainly in their recent history. The caught ones had a median failure rate of 0.40 over the last 20 runs and came a median of 1 run after the last failure. The missed ones had a rate of 0.05 and came 9 runs after it. The network therefore warned mainly about workflows that were already unstable. It missed 2,304 of the 3,786 first failures, most of them in quiet workflows.

## 5.7 Checks

Five checks supported the results. The gradient check agreed with finite differences to within $4.5 \times 10^{-8}$, so the hand-written backpropagation was correct. With the training labels shuffled in every fold, five times over, the network's pooled AP averaged 0.046 (0.022 to 0.107) against a prevalence of 0.028. The most likely reason is not a leak: a network trained on noise is close to a random function of its inputs, and when it happens to rise with the failure-history features, it ranks some projects' first failures well, because those features separate them on their own. The leak tests all passed, and an untuned XGBoost gave 0.022 shuffled against 0.226 with the true labels. The network reached a mean AP of 0.276 in the within-project time check and 0.246 in the global one, so it also worked on later runs. Finally, five single-seed networks gave a mean AP of 0.231 with a standard deviation of 0.002, from 0.230 to 0.234. Their precision ranged from 27.0% to 27.9% and their recall from 38.0% to 40.4%. The four history-based models differed by at most 0.007, less than twice this spread across seeds.

## 5.8 Calibration

A model is calibrated when its scores match observed rates: of the runs scored 0.3, about 30% fail \cite{niculescu}. The raw scores of the network were not calibrated (Figure 9, left). Runs scored near 0.8 failed about 17% of the time, because the class weights pushed every score up. Platt scaling, fitted on the inner folds, fixed this (Figure 9, right). For the network, the Brier score fell from 0.139 to 0.023, and the expected calibration error from 0.253 to 0.002. A constant score at the base rate has a Brier score of 0.027. The raw scores were therefore worse than that constant, and the calibrated scores were better. The AP of every fold stayed the same, because the mapping keeps the order of the scores. The pooled AP moved only from 0.247 to 0.246, because each fold had its own mapping. All four history-based models showed the same pattern, with calibrated errors between 0.001 and 0.005.

```{=latex}
\begin{figure}[!htb]\centering
\includegraphics[width=0.3\textwidth]{figures/cv_calibration_M6.png}\hspace{1.5em}\includegraphics[width=0.3\textwidth]{figures/cv_calibration_M6_platt.png}
\caption{Calibration of the network: observed first-failure rate against the predicted score, before (left) and after (right) Platt scaling. The right panel's axes run only to about 0.18, because calibrated risks are small. The dashed line is perfect calibration.}
\end{figure}
```

## 5.9 Critical Analysis

The network became the main model because the feedback on the proposal recommended a more critical approach than logistic regression, not because it scored higher. The choice was made after the results were known, and the results show no advantage. The network matched the logistic regression (p = 0.90) and the random forest, and it was slightly behind XGBoost per project (p = 0.021). On this data, the extra capacity of the network brought no measurable gain.

The error analysis gives a likely reason. Two history features carried most of the signal. The logistic regression chose the same penalty, $\lambda = 0.1$, in all five folds and scored within 0.007 of the network in mean AP. This suggests that the signal in these features is close to linear, which leaves the hidden layers little to add. What the network did add was a verified, hand-written implementation and the smallest generalisation gap among the non-linear models. The gains over earlier work came from the history features and the leak-free design, not from the model.

The network did not solve the whole problem. It missed 61% of first failures, mostly quiet ones in workflows without recent failures (Section 5.6), and the current features do not describe them. Its lift of 8.8 against 1.9 for the copy rule shows that it did far more than repeat the last result, but its alarms still leaned on recent instability.

## 5.10 Threats to Validity

The threats follow the four standard categories for empirical software engineering \cite{wohlin}.

For construct validity, the target treats every failure after a pass as an onset, including failures from outside causes such as a service outage. The H5 subgroup reports these separately. AP measures ranking quality, which suits a review queue but not a fixed rule.

For internal validity, leakage was the main risk, and three traps were fixed and tested. Settings and thresholds were chosen by nested cross-validation, so the held-out projects never influenced a choice \cite{cawley}. The main model was chosen after the results, for the reason given in Section 5.9. The report therefore gives all four history-based models and the per-project tests.

For conclusion validity, runs of one project are related, so the intervals resampled whole projects and the tests compared projects, not runs. With 28 projects, small differences, such as network against random forest, cannot be told apart.

For external validity, the 32 projects are large, active and open source, and the data covers 14 months, but unevenly: many projects span about 58 weeks, VS Code only 1.3. The results are not shown for small or private projects, other CI services, or later periods.

## 5.11 Limitations

The dataset has no build logs, test results or changed file types, so features of those kinds were not tested. The precision of about 28% meant that most alarms were still false, which suits a review queue better than an automatic block.

# 6 CONCLUSION

This project moved first-failure prediction from Travis CI to GitHub Actions, one workflow at a time. The design followed the proposal, and the main change was the move from logistic regression to a neural network (Section 3.6). It used leakage-safe history features and nested cross-validation over the whole dataset, with whole projects held out. Every-run accuracy was dominated by persistence: the copy rule was 94.8% accurate and caught no first failure. On the honest target, the hand-written neural network reached an average precision of 0.235, about 9 times random, with 27.8% precision and 39.1% recall. It matched the logistic regression of the proposal and the random forest, and it stayed within 0.01 of XGBoost per project. Its extra capacity brought no measurable gain: the history of the workflow, not the model and not the change itself, carried the signal. Platt scaling turned the scores into usable risks without changing the ranking. The two-feature version of the Jin and Servant predictor that motivated the project scored at random on this data, while all history-based models were about 8 to 9 times better than random.

Four steps remain for future work. First, an external test: score the frozen model on public repositories outside the 32, with runs pulled from the GitHub API, since GitHub records every result. Second, a check on small and private projects. Third, features for quiet workflows and pull requests, such as test results and changed file types, where the current model missed most first failures. Fourth, a warning inside CI that scores each run before it starts and flags the riskiest 1% for a person to check.

```{=latex}
\newpage
{\small
\renewcommand{\refname}{REFERENCES}
\begin{thebibliography}{99}
\setlength{\itemsep}{0pt}
\bibitem{sanusi} F. A. Sanusi and J. O. Faruna, ``An empirical dataset combining repository metrics and pipeline workflows for predictive software analytics,'' \emph{Data in Brief}, vol. 68, Art. no. 113128, 2026.
\bibitem{jin} X. Jin and F. Servant, ``A cost-efficient approach to building in continuous integration,'' in \emph{Proc. ICSE}, 2020.
\bibitem{talebzadeh} A. Talebzadeh Bardsiri, T. Mens, A. Decan, T. Degueule, and J.-R. Falleri, ``Stuck on red? Understanding GitHub Actions failing streaks,'' arXiv:2610.41863, 2026.
\bibitem{mishra} L. N. Mishra, A. Rangari, S. Nagrare, and S. K. Nayak, ``A taxonomy for detecting and preventing temporal data leakage in machine learning-based build prediction: A dual-platform empirical validation,'' \emph{PLOS ONE}, vol. 21, no. 5, Art. no. e0340167, 2026.
\bibitem{li} J. Li, Y. Zhang, T. Wang, and Y. Wu, ``GHA-BFP: Framework for automated build failure prediction in GitHub Actions,'' in \emph{Proc. APSEC}, 2024.
\bibitem{saidani} I. Saidani, A. Ouni, and M. W. Mkaouer, ``Improving the prediction of continuous integration build failures using deep learning,'' \emph{Automated Software Engineering}, vol. 29, no. 1, 2022, doi: 10.1007/s10515-021-00319-5.
\bibitem{chen} B. Chen, L. Chen, C. Zhang, and X. Peng, ``BuildFast: History-aware build outcome prediction for fast feedback and reduced cost in continuous integration,'' in \emph{Proc. ASE}, 2020.
\bibitem{hong} Y. Hong et al., ``Practitioners' challenges and perceptions of CI build failure predictions at Atlassian,'' in \emph{Companion Proc. FSE}, 2024, doi: 10.1145/3663529.3663856.
\bibitem{raven} G. Sun, S. Habchi, and S. McIntosh, ``RavenBuild: Context, relevance, and dependency aware build outcome prediction,'' \emph{Proc. ACM Softw. Eng.}, vol. 1, no. FSE, Art. no. 45, 2024.
\bibitem{kaufman} S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, ``Leakage in data mining: Formulation, detection, and avoidance,'' \emph{ACM Trans. Knowledge Discovery from Data}, vol. 6, no. 4, Art. no. 15, 2012.
\bibitem{precisebuildskip} X. Jin and F. Servant, ``Which builds are really safe to skip? Maximizing failure observation for build selection in continuous integration,'' \emph{J. Systems and Software}, vol. 188, Art. no. 111292, 2022.
\bibitem{hybridcisave} X. Jin and F. Servant, ``HybridCISave: A combined build and test selection approach in continuous integration,'' \emph{ACM Trans. Software Engineering and Methodology}, 2023, doi: 10.1145/3576038.
\bibitem{golzadeh} M. Golzadeh, A. Decan, and T. Mens, ``On the rise and fall of CI services in GitHub,'' in \emph{Proc. SANER}, 2022.
\bibitem{breiman} L. Breiman, ``Random forests,'' \emph{Machine Learning}, vol. 45, no. 1, pp. 5--32, 2001.
\bibitem{xgboost} T. Chen and C. Guestrin, ``XGBoost: A scalable tree boosting system,'' in \emph{Proc. KDD}, 2016.
\bibitem{grinsztajn} L. Grinsztajn, E. Oyallon, and G. Varoquaux, ``Why do tree-based models still outperform deep learning on typical tabular data?,'' in \emph{Proc. NeurIPS Datasets and Benchmarks Track}, 2022.
\bibitem{rumelhart} D. E. Rumelhart, G. E. Hinton, and R. J. Williams, ``Learning representations by back-propagating errors,'' \emph{Nature}, vol. 323, pp. 533--536, 1986.
\bibitem{kingma} D. P. Kingma and J. Ba, ``Adam: A method for stochastic optimization,'' in \emph{Proc. ICLR}, 2015.
\bibitem{he} K. He, X. Zhang, S. Ren, and J. Sun, ``Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification,'' in \emph{Proc. ICCV}, 2015, pp. 1026--1034.
\bibitem{platt} J. C. Platt, ``Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,'' in \emph{Advances in Large Margin Classifiers}, A. J. Smola, P. Bartlett, B. Sch\"olkopf, and D. Schuurmans, Eds. MIT Press, 1999, pp. 61--74.
\bibitem{davis} J. Davis and M. Goadrich, ``The relationship between precision-recall and ROC curves,'' in \emph{Proc. ICML}, 2006.
\bibitem{saito} T. Saito and M. Rehmsmeier, ``The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,'' \emph{PLOS ONE}, vol. 10, no. 3, Art. no. e0118432, 2015.
\bibitem{wilcoxon} F. Wilcoxon, ``Individual comparisons by ranking methods,'' \emph{Biometrics Bulletin}, vol. 1, no. 6, pp. 80--83, 1945.
\bibitem{holm} S. Holm, ``A simple sequentially rejective multiple test procedure,'' \emph{Scandinavian Journal of Statistics}, vol. 6, no. 2, pp. 65--70, 1979.
\bibitem{niculescu} A. Niculescu-Mizil and R. Caruana, ``Predicting good probabilities with supervised learning,'' in \emph{Proc. ICML}, 2005.
\bibitem{wohlin} C. Wohlin, P. Runeson, M. H\"ost, M. C. Ohlsson, B. Regnell, and A. Wessl\'en, \emph{Experimentation in Software Engineering}. Springer, 2012.
\bibitem{cawley} G. C. Cawley and N. L. C. Talbot, ``On over-fitting in model selection and subsequent selection bias in performance evaluation,'' \emph{J. Machine Learning Research}, vol. 11, pp. 2079--2107, 2010.
\end{thebibliography}
}
```
