# Before the Build Breaks: slide content (8 slides)

Plain, spoken version of the deck. Every number comes from Deliverable 2.
Each slide lists what is on screen, then what you say ("Say").

## 1. Title

On screen:
- BEFORE THE BUILD BREAKS
- Can we warn a developer before the first failure?
- Damola Olutoke, 1348610, COMP-5011 Machine Learning and Neural Networks

Say: Every time a developer changes code, GitHub Actions builds and tests it. Before the run starts, I want to predict whether it will be the first one to fail.

## 2. Builds break in streaks

On screen:
- pass, pass, FAIL, FAIL, FAIL, pass
- Arrow on the first FAIL: "this one"
- The first failure is the surprise. After it, everyone can see the red.
- My question: will this run be the first failure? Yes or no.
- Figure: eight real runs from the curl project

Say: When a build breaks, it usually stays broken until someone fixes it. The later failures tell the team nothing new. The first one is the surprise, so that is the one I predict. The answer is yes or no, so this is binary classification.

## 3. It is easy to look smart

On screen:
- 56.1%: after a failure, the next run fails
- 2.8%: after a pass, the next run fails
- 94.8%: accuracy of "copy the last result"
- 0: first failures that rule catches
- 7 studies reviewed. One predicts the first failure, and not on GitHub Actions.

Say: A rule that copies the last result is right almost 95% of the time. It still catches no first failures, because it only repeats what it already saw. So I do not judge the model by accuracy.

## 4. The data

On screen:
- 303,079 rows, then 136,831 runs that follow a pass, then 3,786 first failures
- 32 open-source projects, 14 months
- First failures are 2.8% of runs, from 0% to 23.6% per project
- Figure: first-failure rate per project
- Source: Sanusi and Faruna (2026), Data in Brief

Say: Each row is one test run, joined to the code change that started it. First failures are rare, but 3,786 examples are enough to learn from. Some projects fail far more often than others. Deno is the extreme case.

## 5. What the model sees

On screen:
- What changed: lines, files, commit message
- How the run started: push, pull request, schedule
- What happened before: recent failures in this workflow (my addition)
- Rule: the model sees only the past, never the future
- Model: logistic regression, written by hand in numpy
- Compared with 5 simpler baselines, including a random forest

Say: The model gets three kinds of clues. The third kind, the recent history of the workflow, is my addition. Each history clue uses only earlier runs, so the model cannot cheat by seeing the future.

## 6. How the model learns

On screen:
- Guess: p = σ(Xw)
- Measure the error: weighted cross-entropy + (λ/2)‖w‖²
- Step downhill: w ← w − η∇L
- ∇L = (1/n) Xᵀ [c ⊙ (p − y)] + λw
- The loss is a bowl with one bottom, so the steps find it
- Rare first failures get more weight, so the model cannot ignore them
- Stop after 5,000 steps, or earlier once the change is below 10⁻⁶

Say: This is gradient descent. The model makes a guess, measures how wrong it is, and takes a small step that reduces the error. The weights c make each first failure count as much as all the passing runs together. Because the loss has one minimum, the result does not depend on where I start.

## 7. How I test it

On screen:
- Test 1, does it work tomorrow? Train on earlier runs, test on later ones. 5-fold cross-validation forward in time, then one final test on the last 15%.
- Test 2, does it work on a new project? 5-fold cross-validation that holds out whole projects.
- Never shuffle the runs. Shuffling lets the future leak into training.
- Score: how high the real first failures rank, against random guessing (average precision)

Say: I use 5-fold cross-validation in two ways. The first respects time, and the second keeps whole projects out of training. I score the model by how well it ranks real first failures above the rest, and I compare that with random guessing.

## 8. What I expect to find

On screen:
- H1: high accuracy comes mostly from copying the last result
- H2: the model beats random guessing on first failures
- H3: the workflow's history helps
- H4: the model does worse on projects it has never seen
- H5: failures with no code change stay hard to predict
- Figure: the eight-step plan
- Results by 13 December

Say: The first three hypotheses test the idea. The last two test where it stops working. Both kinds of answer are useful.
