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

2. THE MODEL. The model is logistic regression. It gives a probability of failure, not just yes or no, so a team can choose how many alarms it wants.

3. HOW IT LEARNS. I train it with full-batch gradient descent, the method from class. It handles the class weights and the L2 penalty in one simple update.

4. THE CHECK. As a check, I also solve the same loss with Newton-Raphson, the second method from the logistic regression lecture. The loss is a bowl with one bottom, so both routes must land on the same beta.

5. MY BASELINES. The bottom row shows what I compare. The five models on one stem, M0 to M4, are my baselines. M0 always says pass. M1 copies the last result. M2 guesses at random. M3 is my logistic regression without the history features, close to what earlier work used. M4 is a random forest, a stronger model that can learn curved patterns.

6. MY FINAL MODEL. M5, on its own in blue, is my final model: logistic regression with all three groups of features. M5 against M3 shows what history adds. M5 against M4 shows whether a simple model is enough.

IF ASKED.

Q. Why not deep learning? A. Each run has 31 numbers, not images or text. Logistic regression gives a probability, its weights can be read, and its loss has one minimum, so training always finds the best answer. The random forest checks whether a more flexible model finds much more.

Q. How do you choose lambda and the threshold? A. By 5-fold cross-validation on the training period only, from seven lambda values between 0.0001 and 100. The test data never chooses anything.

Q. Is it all written by hand? A. Yes. Logistic regression, gradient descent and Newton are in numpy. scikit-learn is used only as a check and for the random forest.

## Slide 11: How the model learns

1. GUESS. This is full-batch gradient descent, as in class. Step one, the model makes a guess: p equals sigma of X beta.

2. MEASURE THE ERROR. Step two, it measures the error, J of beta. That is the negative log-likelihood from class, with class weights and an L2 penalty added.

3. STEP DOWNHILL. Step three, it takes a step downhill: beta becomes beta minus alpha times the gradient. The class weights make all the first failures together count as much as all the passing runs together, so the model cannot ignore the rare class.

4. STEP SIZE AND STOPPING. The learning rate alpha starts at 1, which is safe because the features are standardised, and it is halved whenever a step would make the error go up. Training stops once beta changes by less than 10 to the minus 6, the stopping rule from class, or after 5,000 steps.

5. THE PICTURE. In the picture, the orange dots are the gradient-descent steps, 127 of them for my final model. The blue dashed jumps are the Newton-Raphson steps, only 7, because Newton uses the curvature of the bowl as well as its slope.

6. THE CHECK. For my final model, gradient descent takes 127 steps and Newton takes 7, and they land on the same beta within 0.001%. scikit-learn agrees with Newton to within 10 to the minus 7. That is how I know my gradient descent is correct.

IF ASKED.

Q. Why full batch and not stochastic? A. The training data fits in memory, about 116,000 runs by 31 features, so each step can use every run. The error then goes down at every step, and gradient descent reaches the same exact minimum as Newton.

Q. Why is the loss a bowl? A. Cross-entropy for logistic regression is convex, and the L2 penalty makes it strictly convex, so there is exactly one bottom, and the start point does not matter.

Q. Is the intercept penalised? A. No, only the weights.

Q. Why not use Newton for everything? A. Here Newton is cheap, so I use it to speed up the lambda search, but the final models are trained by gradient descent, the course method.

## Slide 12: How I test it

1. TEST 1, TOMORROW. I test the model in two ways, and both use 5-fold cross-validation. Test 1 asks: does it work tomorrow? The runs stay in time order. Each fold trains on earlier runs and checks on the next block. The last 15% of the timeline, the black block, is the final test, and I use it only once, at the very end. So the training set is the first 85%, 116,306 runs, and the test set is the last 15%, 20,525 runs.

2. TEST 2, NEW PROJECTS. Test 2 asks: does it work on a new project? Each round holds out whole projects, about six at a time, and trains on the rest.

3. NO SHUFFLING. I never shuffle the runs, because shuffling puts future runs into training.

4. THE SCORE. I score the model by average precision. It measures how well the model ranks the real first failures above the other runs. Random guessing scores the share of first failures, about 2.8% overall.

5. ALERT BUDGET. I also ask a practical question: if a team looks only at the top 1% or 5% of runs, how many of those are real first failures?

6. THE RESULT. The bottom row of each card is my final model, M5. On the test set, 20.1% of its alarms are real first failures, and it catches 35.7% of all first failures. A random guess gets 1.6%, so about 1 in 5 alarms is real instead of about 1 in 60. On new projects, precision is 27.6% and recall is 38.7%, against 2.8% for a random guess.

IF ASKED.

Q. How does the model decide when to raise an alarm? A. I chose the threshold with the best F1 on the validation folds of the training period, before I looked at the test set.

Q. Why is Test 2 higher than Test 1? A. First failures are more common in the held-out projects, 2.8% against 1.6%, so a high precision is easier there. Against a random guess, Test 1 is about 13 times better and Test 2 about 10 times better.

Q. Why do you need a training set and a test set at all? A. A model always looks better on the data it learned from, because it can memorise that data. My goal is to predict future runs, so the test set plays the role of the future: runs the model never saw. Training folds teach the model, validation folds choose lambda and the threshold, and the test set gives one honest score, used once.

Q. Is cross-validation not enough? A. Not on its own. Cross-validation chooses my settings, so its score is already used up by those choices. The test set is the one score that no decision touched.

Q. Is random guessing the same in the final test? A. No. First failures are rarer in the last months, about 1.6%, so I always compare a score with the random level of the same test set.

Q. How do you know that a difference is real? A. I compare models project by project with a Wilcoxon signed-rank test, and I correct for many comparisons with the Holm method. I also report 95% intervals from 1,000 bootstrap resamples of whole projects, because runs from the same project are not independent.

Q. In Test 2, where do you tune lambda? A. Inside the training projects only, with a second grouped split, so the held-out projects stay unseen.

## Slide 13: What I found

1. THE IDEA TESTS. Before testing, I wrote down five hypotheses. The first three test the idea. H1: high accuracy comes mostly from copying the last result. H2: the model beats random guessing on first failures. H3: the workflow's recent history helps, which I test by comparing the model with and without the history features.

2. THE LIMIT TESTS. The last two test where it stops working. H4: the model does worse on projects it has never seen. H5: failures with no code change stay hard to predict, for example a flaky test or an outside service that is down. About 14% of first failures happen on the same commit as the previous passing run.

3. WHAT I FOUND. H1, H2 and H3 are supported. Copying the last result gives high accuracy but catches no first failures. History is what makes the model work. H4 holds only partly. The raw score is higher on new projects, because first failures are more common there, but the model is less far ahead of random. H5 is not supported, which is good news: the model finds failures with no code change about 13 times better than random.

IF ASKED.

Q. So, did it work? A. Yes. On the test set, about 1 in 5 alarms is a real first failure, against about 1 in 60 for a random guess. It catches about a third of all first failures.

Q. Why is H4 only partly supported? A. Average precision is higher on new projects, 0.227 against 0.178, but first failures are also more common there. Compared with a random guess, the model drops from 11.4 times better to 8.6 times better. So it is weaker on new projects, but not by much.

Q. Why include hypotheses that can fail? A. A clear limit is also a result. H4 and H5 tell a team where not to trust the model.

## Slide 14: What I do differently

1. THE SUMMARY. This slide puts my project side by side with the closest study, Jin and Servant, the only earlier work that predicts the first failure.

2. PLATFORM. They used Travis CI. I use GitHub Actions, the CI service most projects use now.

3. UNIT. They followed one build sequence per project. A GitHub project runs many workflows side by side, so I follow each workflow on its own.

4. FEATURES. Their tool skips builds, so past results were often unknown and they left them out. My model only warns, so every run still happens, and I add history features built only from finished runs.

5. TESTING. They used random folds, so later builds could help train the model. I keep time order, and I also test on projects that the model never saw.

6. THE POINT. So the model cannot look good by copying the last result, or by seeing the future.

7. NEXT. To finish, here is what comes next.

IF ASKED.

Q. Is logistic regression new? A. No. The algorithm is standard. What is new is the target on this platform, the per-workflow history features, and the stricter testing.

Q. What is your main contribution, in one line? A. Predicting the first failure on GitHub Actions, one workflow at a time, with history features from finished runs, tested so that the model cannot see the future.

## Slide 15: Future work

1. LIVE REPOSITORIES. The next step is an external test. I take public repositories that are not in my 32 and pull their runs from the GitHub API. Then I build the same features and score the frozen model on them. GitHub records every pass and fail, so the true answers come with the data.

2. SMALLER PROJECTS. All 32 projects are large open-source projects. Small and private projects can behave differently, so I want to check the model on them too.

3. SCORES YOU CAN READ. The class weights push the scores up, so a score of 0.7 is not a 70% risk. Calibration fixes that, and then a team can read the number directly.

4. A WARNING INSIDE CI. Finally, the model can run inside GitHub Actions itself. It scores each run before it starts and flags the riskiest 1% for a person to check.

5. CLOSE. Thank you. I am happy to take questions.

IF ASKED.

Q. Why not do the external test now? A. It needs the same data collection as the original dataset, with the commit details of every run, so it takes careful work. It is my next step.

Q. How do you calibrate the scores? A. With Platt scaling or isotonic regression, fitted on the validation folds only, so the test set stays untouched.

Q. Does the model need retraining for a new project? A. No. For the external test the model stays frozen. A new project only needs its own past runs for the history features.
