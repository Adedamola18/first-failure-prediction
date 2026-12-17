# Speaker notes: Before the Build Breaks

## Slide 1: Before the build breaks

1. GREETING. Good morning. I am Damola Olutoke, student number 1348610, and this is my COMP-5011 project, titled "Before the Build Breaks".

2. THE SETTING. Every time a developer changes code, GitHub Actions builds and tests it. Most runs pass. When one fails, the next few usually fail too.

3. MY QUESTION. My question is this: before a run starts, can I predict that it will be the first one to fail?

IF ASKED.

Q. What is GitHub Actions? A. It is the service on GitHub that builds and tests a project by itself each time someone pushes code or opens a pull request. One automatic build is called a workflow run.

Q. Why do your documents say onset? A. The onset is the first failed run after a passing run in the same workflow. On the slides I call it the first failure.

## Slide 2: Why I am solving this problem?

1. THEN AND NOW. Why solve this now? Then, a person wrote each change and a person watched each build. Now, AI coding agents write many changes at once, so there are more runs and fewer people watching each one.

2. THE PROBLEM. A red build is easy to see after it happens. By then, the broken change can already block the rest of the team. So the warning must come before the build breaks.

3. WHAT A WARNING GIVES. If a model says that this run is likely to be the first failure, a developer can review that change first, run extra tests, or hold the merge.

IF ASKED.

Q. Is this only about AI agents? A. No. The problem is old. More automated changes make it bigger, because there are more runs and less attention for each run.

Q. Why not just make the tests faster? A. A test still has to run before you know the answer. A prediction is ready before the run starts, at almost no cost, so it can decide which runs need a person first.

## Slide 3: Builds break in streaks

1. THE PICTURE. This is a real day of continuous integration on Home Assistant, one of the largest open-source projects on GitHub. The list is newest at the top.

2. THE STREAK. At 1:44 PM a change broke the build. The next five changes failed too, because nobody had fixed it yet, and the build stayed red for over six hours.

3. WHY THE FIRST ONE. Those later failures tell the team nothing new. The first one, outlined in orange, is the surprise, so that is the one I predict.

4. THE ARROWS. The two small grey arrows mark the only runs in this picture that my model is asked about: the pass at 12:57 PM, which is a 0, and the first failure at 1:44 PM, which is a 1. Every other run here follows a failure, so I leave it out.

5. THE TASK. The answer for each run is yes or no, so this is binary classification.

6. THE DATA. This exact streak is in my dataset. I hid the cancelled runs, because my data drops them too, and I hid the contributors' names.

IF ASKED.

Q. Why not predict every failure? A. After the first failure, the next ones are easy. The build is already red, and copying the last result gets them right. Only the first failure is a surprise.

Q. How long are the streaks? A. Most are short. About 68% of the 3,829 failing streaks in the data are a single failed run, so a warning has to come before the run, or it comes too late.

## Slide 4: It is easy to look smart

1. THE NUMBERS. These numbers come from the dataset that I describe in a moment. This slide shows why accuracy can fool us. After a failure, the next run fails 56.1% of the time. After a pass, the next run fails only 2.8% of the time.

2. THE COPY RULE. So a rule that copies the last result is right 94.8% of the time. But it catches zero first failures, because a first failure always comes right after a pass, and after a pass the rule always says pass.

3. ALWAYS PASS. About 97 of 100 kept runs pass, so saying pass every time is about 97% right, and it is useless.

4. MY SCORES. That is why I do not judge the model by accuracy. I use two questions. Precision: when it raises an alarm, how often is it a real first failure? Recall: of all the real first failures, how many does it catch?

5. THE GAP. Most earlier studies predict every run, so they walk straight into this trap. Only one study predicts the first failure, and it used Travis CI, not GitHub Actions. The next slide shows them.

IF ASKED.

Q. Is the copy rule a fair baseline? A. Yes. A model trained on all runs can learn this rule by accident, so it is the first thing my model must beat. It is model M1 on the method slide.

Q. Why not use the F1 score alone? A. F1 needs one fixed threshold. My main score, average precision, judges the whole ranking, and I add precision at fixed alert budgets.

## Slide 5: What others predicted

1. THE FIELD. These are the main studies on predicting CI build results.

2. EVERY RUN. Four of them, Mishra, Li, Saidani and Chen, predict the result of every run. As the last slide showed, a model like that can score well just by repeating the last result.

3. NO MODEL. Hong and colleagues build no predictor. They analyse build failures and survey developers at Atlassian.

4. THE CLOSEST. Only Jin and Servant predict the first failure. They did it on Travis CI, to skip builds and save cost. That is the study closest to mine.

5. MY MOVE. My project predicts the first failure on GitHub Actions, which none of these studies does.

IF ASKED.

Q. How is your work different from Jin and Servant? A. In three ways. They worked on Travis CI, and I work on GitHub Actions, one workflow at a time. They left out the previous results, because their tool skips builds, so those results are often unknown. I add history features from finished runs. And they used random folds, so later builds could train the model. My folds keep time order and also hold out whole projects.

Q. Did you beat them? A. The data, the platform and the scores are different, so the numbers cannot be compared directly. My work moves the task to GitHub Actions and makes the testing stricter.

Q. What about the study of failing streaks? A. Talebzadeh Bardsiri and colleagues describe failing streaks in GitHub Actions, but they build no model. I use their definition of a streak.

Q. Why does Travis CI matter? A. Golzadeh and colleagues showed that GitHub Actions replaced Travis CI as the most common CI service on GitHub within 18 months of its release.

## Slide 6: Here goes the methodology

1. THE TURN. That was the problem. Here goes the methodology of the project.

2. THE ROADMAP. It has six steps: the data, the features the model sees, the traps I avoided, the model, how it learns, and how I test it.

## Slide 7: The data

1. SOURCE. The data is a public dataset by Sanusi and Faruna from 2026. The data is from Mendeley Data.

2. SIZE. It has 303,079 rows from 32 open-source projects and 384 workflows, over 14 months, from February 2025 to April 2026. Each row is one workflow run, joined to the commit that started it.

3. FILTER AND LABEL. This step is data filtering and first-failure labelling. I keep only runs that passed or failed, and only runs whose previous run in the same workflow passed, because only those runs can be a first failure.

4. RESULT. That leaves 136,831 runs, and 3,786 of them are first failures, which is 2.8%.

5. PROJECTS. The rate differs a lot between projects, from 0% up to 23.6% for Deno. That is why I also test the model on projects that it never saw in training.

IF ASKED.

Q. What exactly did you remove? A. First, the 113,616 rows with no workflow run. Then the skipped, cancelled and other unfinished runs, which leaves 145,839 runs that passed or failed. Then the 384 first runs of each workflow, which have no previous run, and the 8,624 runs that follow a failure.

Q. Why drop cancelled and skipped runs? A. They have no pass or fail result, so they cannot be labelled.

Q. Is 3,786 enough? A. Yes. A common rule of thumb asks for at least 10 positive examples for each input. My model has 31 inputs, so I have more than 100 first failures for each input.

Q. What about Deno? A. It is the extreme case. Deno has 1.4% of the runs but 12% of the first failures. The test on unseen projects shows whether one project like Deno drives the results.

## Slide 8: What the model sees

1. THE IDEA. The model gets 31 features in three groups, and every feature is known before the run starts.

2. WHAT CHANGED. First, what changed: lines added and removed, files touched, the length of the commit message, whether it is a merge, and whether the commit is the same one as in the previous run.

3. HOW IT STARTED. Second, how the run started: a push, a pull request, a schedule or another event, and whether it is on the main branch.

4. WHAT HAPPENED BEFORE. Third, what happened before: how often this workflow failed recently, how long since its last failure, and how often this project had first failures in the past. The third group is my addition.

5. THE COUNT. In total there are 31 features: 9 about the change, 10 about the trigger, and 12 about history.

IF ASKED.

Q. Which history features exactly? A. The failure rate over the last 5, 10 and 20 finished runs, a moving average that weighs recent runs more, the runs and hours since the last failure, whether the workflow never failed, the hours since the previous run, whether the previous run had finished, the count of finished runs, and the project's earlier first-failure rate.

Q. What is EWMA? A. An exponentially weighted moving average of failures. After each finished run, the score becomes 0.3 times this result plus 0.7 times the old score, so it remembers the whole history but listens most to the latest runs.

Q. Why log-scale the change sizes? A. A few commits change thousands of lines. The log stops those few from dominating the model.

Q. Are the features standardised? A. Yes. Each feature is scaled with the mean and spread of the training data only.

Q. Did the dataset give you these features? A. No. The dataset has 38 raw columns, many of them IDs, names and timestamps. I built the 31 features from those columns, and the 12 history features do not exist in the raw data at all.

## Slide 9: Traps I avoided

1. WHAT A LEAK IS. Before I trained anything, I checked for leaks. A leak is a feature that secretly contains the answer. I found three.

2. TRAP 1, RUN ORDER. A rerun keeps its original creation time but gets a new start time. When I sorted by start time, my count was 3,784, two short. When I sorted by creation time, I got exactly the 3,786 first failures from my first report.

3. TRAP 2, UNFINISHED HISTORY. In 26% of runs, the previous run was still going when the new run was created, so its result was not known yet. My history features use only runs that had finished.

4. TRAP 3, A LEAKING COLUMN. The dataset has a run attempt number. It is the final attempt number, and it goes up when people rerun a failed build. Reruns have a first-failure rate of 8.1% against 2.7%, so this column partly contains the answer. I left it out.

5. LAST CHECK. I shuffled the answers and trained again. The model fell to the level of random guessing. That shows it learns real patterns, not a leak.

IF ASKED.

Q. Did you drop the 26%? A. No. Those runs stay in. Their history features use only finished runs, and one feature records whether the previous run had finished.

Q. How do you make sure that no feature sees the future? A. Automated tests rebuild the history by brute force and compare, and another test changes later outcomes and checks that earlier rows do not change.

## Slide 10: How I solve it

1. THE TASK. This is the whole method on one slide. The task is binary classification: is this run the first failure, 1, or not, 0.

2. THE MODEL. The model is a neural network, a multilayer perceptron. The 31 features go in, two hidden layers of 64 and 32 neurons mix them, and one output neuron gives the probability of a first failure.

3. HOW IT LEARNS. I wrote the network by hand in numpy. Backpropagation gives the gradient of the error for every weight, and mini-batch gradient descent takes a small step downhill on each batch of runs. The class weights and the L2 penalty sit inside the loss.

4. THE CHECK. A network has no single answer to compare against, so I check the gradients instead. For each weight, I compare the backpropagation slope with a slope measured by nudging the weight up and down. The two agree to within 4.5 times 10 to the minus 8.

5. MY BASELINES. The bottom row shows what I compare. M0 always says pass. M1 copies the last result. M2 guesses at random. M3, labelled "No history", is the same network without the history features. M4 is a random forest and M5 is XGBoost, two strong tree models. M7 is the logistic regression from my proposal.

6. MY FINAL MODEL. M6, on its own in blue, is my final model: the neural network with all three groups of features. M6 against M3 shows what history adds. M6 against M4 and M5 shows how it compares with strong tree models, and M6 against M7 shows what the network adds over the model of my proposal.

IF ASKED.

Q. Is the network the best model? A. No. The four history-based models are within 0.007 on average. Project by project, XGBoost is slightly ahead, in 21 of 28 projects (p = 0.021). The logistic regression of my proposal scores the same as the network: 0.228 against 0.235 (p = 0.90).

Q. Why a neural network? A. The feedback on my proposal was that logistic regression is too simple and that I should use a more advanced model. I chose the network for that reason, not for its score. On this data it does not beat logistic regression, because two history features carry most of the signal.

Q. Why not a CNN? A. A CNN looks for local patterns in grid data, such as images. Each run is one row of 31 numbers, so a multilayer perceptron is the right kind of network.

Q. How do you choose the layer sizes? A. By cross-validation inside the training projects only: two sizes, five L2 strengths from 0.001 to 0.5, and 2, 5, 10 or 20 passes over the data. No fold chose 20 passes or a penalty above 0.01.

Q. Is it all written by hand? A. The network, backpropagation and the training loop are in numpy. The random forest comes from scikit-learn and XGBoost from its own library.

## Slide 11: How the network learns

1. GUESS. Step one, the network makes a guess. Each hidden layer takes a weighted sum of the layer before and bends it with ReLU, which keeps positive values and sets negative ones to zero. The output neuron turns the last sum into a probability with sigma.

2. MEASURE THE ERROR. Step two, it measures the error, J. That is the weighted cross-entropy from class, plus an L2 penalty on the weights. The class weights make all the first failures together count as much as all the passing runs together, so the network cannot ignore the rare class.

3. BACKPROPAGATE, THEN STEP. Step three, backpropagation uses the chain rule to get the slope of the error for every weight, from the output back to the inputs. Then gradient descent takes a small step downhill. Each step uses a batch of 512 runs, and the Adam rule sets the size of each step.

4. THE NUMBERS. The network scores 0.284 average precision on its own training runs and 0.235 on projects it never saw. That small gap means it does not just memorise. The random forest drops from 0.440 to 0.235, a much larger gap. The logistic regression of my proposal drops from 0.253 to 0.228, a smaller gap still, because it can only draw a straight line. The gradient check agrees to within 4.5 times 10 to the minus 8, so the backpropagation is correct.

5. THE PICTURE. The picture shows the shape of the network: 31 inputs, two hidden layers of 64 and 32 neurons, and one output. Only a few circles of each layer are drawn.

IF ASKED.

Q. What settings did you choose? A. Cross-validation inside the training projects chose the settings in each fold: two hidden layers of 64 and 32 neurons in three of five folds (32 and 16 in the other two), an L2 strength of 0.01 in four of five (0.001 in the other), and 5 passes over the data in three folds (10 in the other two). The final scores average three training runs with different random starts.

Q. Why so few passes? A. In every fold, 5 or 10 passes scored best on the validation projects. 20 passes never won.

Q. Why Adam and not plain gradient descent? A. Adam is gradient descent with a step size for each weight, based on its recent gradients. It trains a network much faster and more reliably than one fixed step size.

Q. Is the loss still a bowl with one bottom? A. No. A network's loss has many valleys, so two training runs can end at different weights. That is why the check compares gradients, not final weights, and why I average three runs.

## Slide 12: How I test it

1. NO HOLD-OUT SET. I test the model with cross-validation over the whole dataset, all 136,831 runs, and I never keep a separate test set. Every run is tested once, by a model that never saw it.

2. THE MAIN TEST, NEW PROJECTS. The main test asks: does it work on a new project? The 32 projects are split into 5 groups of about six. Each round trains on four groups and tests on the fifth, so after five rounds every project has been tested once, by a model that never saw it. Inside each round, a second cross-validation on the training projects chooses the settings and the alarm threshold.

3. THE RESULT. Over all runs, 27.8% of the network's alarms are real first failures, and it catches 39.1% of all first failures. A random guess gets 2.8%, so more than 1 in 4 alarms is real instead of about 1 in 36.

4. THE TIME CHECK. The second card asks: does it work tomorrow? The runs stay in time order. Each round trains on earlier runs and tests on the next block, so the model never learns from the future. The network averages 0.246 average precision there, 10.5 times better than random. A second time check, inside each project, gives 0.276, 10.1 times random.

5. THE SCORE. I score the models by average precision. It measures how well a model ranks the real first failures above the other runs. Random guessing scores the share of first failures, about 2.8%.

6. ALERT BUDGET. I also ask a practical question: if a team looks only at the top 1% or 5% of runs, how many of those are real first failures? For the network, 40.9% of the top 1% are real, and 25.2% of the top 5%.

IF ASKED.

Q. Why no separate test set? A. Cross-validation tests every run once, so the result uses all the data instead of one slice. A run is never scored by a model that trained on it.

Q. Why group by project? A. Runs of the same project are alike. A random split puts the same project in training and in testing, so the score comes out too high.

Q. How do you choose the settings without leaking? A. Inside each round, a 3-fold cross-validation grouped by project, on the training projects only, chooses the settings and the threshold. The held-out projects play no part in any choice.

Q. How does the network compare with the other models? A. On average the random forest scores 0.235, XGBoost 0.230, the network 0.235 and the logistic regression 0.228. Project by project, the random forest is not significantly different (p = 0.53), XGBoost is slightly ahead in 21 of 28 projects (p = 0.021), and the logistic regression is the same (p = 0.90).

Q. How many alarms would a team see? A. At its threshold, about 91 a week over all 32 projects, a median of about 2.6 per project per week.

Q. How do you know that a difference is real? A. I compare models project by project with a Wilcoxon signed-rank test and correct for many comparisons with the Holm method. I also report 95% intervals from 1,000 bootstrap resamples of whole projects.

## Slide 13: What I found

1. THE IDEA TESTS. Before testing, I wrote down five hypotheses. The first three test the idea. H1: high accuracy comes mostly from copying the last result. H2: the model beats random guessing on first failures. H3: the workflow's recent history helps, which I test by comparing the network with and without the history features.

2. THE LIMIT TESTS. The last two test where it stops working. H4: the model does worse on projects it has never seen. H5: failures with no code change stay hard to predict, for example a flaky test or an outside service that is down.

3. WHAT I FOUND. H1, H2 and H3 are supported. Copying the last result gives 94.8% accuracy but catches no first failures. History is what makes the model work: without it the network scores 0.041, with it 0.235. H4 is not supported. The network is 8.8 times better than random on new projects against 10.1 times on later runs of the same projects, a 13% drop, below the 25% I set in advance. H5 is not supported, which is good news: the network finds failures with no code change about 17 times better than random. Most of them come from scheduled and other automatic triggers, not from recent failures.

IF ASKED.

Q. So, did it work? A. Yes. Over all runs, more than 1 in 4 alarms is a real first failure, against about 1 in 36 for a random guess. It catches almost 40% of all first failures.

Q. Why is H4 not supported? A. The network does a little worse on new projects than on later runs of known projects, but the drop is 13%, smaller than the 25% I set as the bar. The skill transferred better than I expected.

Q. Where do the H1 numbers come from? A. From all 145,455 pass and fail runs. Copying the last result is right 94.8% of the time and catches no first failures. A network trained to predict every run reaches 95.8% and catches 460.

Q. Why include hypotheses that can fail? A. A clear limit is also a result. H4 and H5 tell a team where not to trust the model.

## Slide 14: What I do differently

1. THE SUMMARY. This slide puts my project side by side with the closest study, Jin and Servant, whose work predicts the first failure.

2. PLATFORM. They used Travis CI. I use GitHub Actions, the CI service most projects use now.

3. UNIT. They followed one build sequence per project. A GitHub project runs many workflows side by side, so I follow each workflow on its own.

4. FEATURES. Their tool skips builds, so past results were often unknown and they left them out. My model only warns, so every run still happens, and I add history features built only from finished runs.

5. TESTING. They used random folds, so later builds could help train the model. I use cross-validation grouped by project over all my runs, so the model is always tested on projects it never saw, and I check time order separately.

6. THE POINT. So the model cannot look good by copying the last result, or by seeing the future.

7. NEXT. To finish, here is what comes next.

IF ASKED.

Q. Is the neural network new? A. No. The network itself is standard. What is new is the target on this platform, the per-workflow history features, and the stricter testing.

Q. What is your main contribution, in one line? A. Predicting the first failure on GitHub Actions, one workflow at a time, with history features from finished runs, tested so that the model cannot see the future.

## Slide 15: Future work

1. LIVE REPOSITORIES. The next step is an external test. I take public repositories that are not in my 32 and pull their runs from the GitHub API. Then I build the same features and score the frozen model on them. GitHub records every pass and fail, so the true answers come with the data.

2. SMALLER PROJECTS. All 32 projects are large open-source projects. Small and private projects can behave differently, so I want to check the model on them too.

3. QUIET FIRST FAILURES. The model warns mainly about workflows that failed recently. It caught none of the 228 first failures in workflows that had never failed, and few on pull requests. Test results and changed file types could describe those.

4. A WARNING INSIDE CI. Finally, the model can run inside GitHub Actions itself. It scores each run before it starts and flags the riskiest 1% for a person to check.

5. CLOSE. Thank you. I am happy to take questions.

IF ASKED.

Q. Why not do the external test now? A. It needs the same data collection as the original dataset, with the commit details of every run, so it takes careful work. It is my next step.

Q. Can a team read the score as a risk? A. Yes, after Platt scaling, which I fitted inside the training projects of each fold. The calibration error fell from 0.253 to 0.002, and the ranking did not change.

Q. Does the model need retraining for a new project? A. No. For the external test the model stays frozen. A new project only needs its own past runs for the history features.
