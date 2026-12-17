"""The models (M0 to M7). The neural network and logistic regression are written by hand in numpy; the trees come from libraries.

M0  always pass           constant score
M1  persistence           score 1 when the latest outcome known at creation is a failure
M2  prevalence            random scores (flags runs at random)
M3  neural network        change and trigger features only (groups A and B): what history adds
M4  random forest         groups A, B and C, scikit-learn
M5  XGBoost               groups A, B and C
M6  neural network        groups A, B and C
M7  logistic regression   groups A, B and C, full-batch gradient descent (the first version's main model, kept as a baseline)

The neural network (MLP) minimises the class-weighted log loss plus an L2 penalty on its weights.
Backpropagation gives the gradients and mini-batch gradient descent (Adam steps) trains it.
The class weights make the onsets carry as much of the loss as all the passing runs together.
gradient_check() compares backpropagation with finite differences.
"""
import numpy as np

from config import SEED


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def class_weights(y):
    """c_i = n / (2 * n_class(i)): each class carries half of the total weight."""
    y = np.asarray(y)
    n, n1 = len(y), int(y.sum())
    return np.where(y == 1, n / (2.0 * n1), n / (2.0 * (n - n1)))


class MLP:
    """Feed-forward neural network, written by hand in numpy: inputs -> ReLU layers -> one sigmoid output.

        J = (1/n) sum_i c_i [ -y_i log p_i - (1 - y_i) log(1 - p_i) ] + (lambda/2) sum of squared weights
    Gradients come from backpropagation (the chain rule, layer by layer); biases are not penalised.
    Training: mini-batch gradient descent with Adam steps, one pass over the shuffled data per epoch.
    Features are standardised with training statistics.
    """

    def __init__(self, hidden=(32, 16), lam=1e-3, lr=1e-3, epochs=30, batch=512, seed=SEED, weighted=True):
        self.hidden, self.lam, self.lr, self.epochs, self.batch, self.seed, self.weighted = hidden, lam, lr, epochs, batch, seed, weighted

    def _std(self, X):
        return (np.asarray(X, float) - self.mu_) / self.sd_

    def init_params(self, d, rng):
        sizes = [d, *self.hidden, 1]
        return [[rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]  # He init

    def forward(self, params, X):
        acts = [X]
        for W, b in params[:-1]:
            acts.append(np.maximum(acts[-1] @ W + b, 0.0))
        W, b = params[-1]
        return acts, sigmoid(acts[-1] @ W + b)[:, 0]

    def loss_and_grads(self, params, X, y, c):
        acts, p = self.forward(params, X)
        eps = 1e-12
        n = len(y)
        J = float(np.mean(c * -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))) + 0.5 * self.lam * sum(np.sum(W ** 2) for W, _ in params))
        delta = (c * (p - y) / n)[:, None]               # dJ/dz at the output
        grads = []
        for i in range(len(params) - 1, -1, -1):
            W, _ = params[i]
            grads.append([acts[i].T @ delta + self.lam * W, delta.sum(axis=0)])
            if i:
                delta = (delta @ W.T) * (acts[i] > 0)      # back through the ReLU
        return J, grads[::-1]

    def fit(self, X, y, X_val=None, checkpoints=()):
        """Train; if X_val is given, keep its scores after each epoch listed in checkpoints (for choosing the epoch count)."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Xs = self._std(X)
        c = class_weights(y) if self.weighted else np.ones(len(y))
        rng = np.random.default_rng(self.seed)
        params = self.init_params(Xs.shape[1], rng)
        m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        b1, b2, t = 0.9, 0.999, 0
        self.history_, self.val_scores_ = [], {}
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(y))
            for s in range(0, len(y), self.batch):
                idx = order[s:s + self.batch]
                J, grads = self.loss_and_grads(params, Xs[idx], y[idx], c[idx])
                t += 1
                for layer, g_layer in enumerate(grads):
                    for k in (0, 1):                     # Adam: running mean and variance of each gradient
                        m[layer][k] = b1 * m[layer][k] + (1 - b1) * g_layer[k]
                        v[layer][k] = b2 * v[layer][k] + (1 - b2) * g_layer[k] ** 2
                        params[layer][k] -= self.lr * (m[layer][k] / (1 - b1 ** t)) / (np.sqrt(v[layer][k] / (1 - b2 ** t)) + 1e-8)
            self.params_ = params
            self.history_.append(self.loss_and_grads(params, Xs, y, c)[0])
            if X_val is not None and epoch in checkpoints:
                self.val_scores_[epoch] = self.predict_proba(X_val)
        self.params_ = params
        return self

    def predict_proba(self, X):
        return self.forward(self.params_, self._std(X))[1]


class LogisticRegressionGD:
    """M7, the first version's main model: class-weighted, L2-regularised logistic regression, written by hand in numpy.

        p = sigma(X beta),  J = (1/n) sum_i c_i CE_i + (lambda/2) ||beta[1:]||^2,  grad J = (1/n) X^T [c * (p - y)] + lambda * beta
    Full-batch gradient descent: alpha starts at 1.0 and is halved when a step would raise J.
    Stops when no element of beta moves by more than tol, or after max_iter steps. The intercept beta[0] is not penalised.
    """

    def __init__(self, lam=1e-3, alpha=1.0, max_iter=5000, tol=1e-6, weighted=True):
        self.lam, self.alpha0, self.max_iter, self.tol, self.weighted = lam, alpha, max_iter, tol, weighted

    def _design(self, X):
        return np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu_) / self.sd_])

    def loss(self, beta, Xd, y, c):
        p = sigmoid(Xd @ beta)
        eps = 1e-12
        return float(np.mean(c * -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))) + 0.5 * self.lam * np.sum(beta[1:] ** 2))

    def gradient(self, beta, Xd, y, c):
        g = Xd.T @ (c * (sigmoid(Xd @ beta) - y)) / len(y)
        g[1:] += self.lam * beta[1:]
        return g

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Xd, c = self._design(X), (class_weights(y) if self.weighted else np.ones(len(y)))
        beta, alpha = np.zeros(Xd.shape[1]), self.alpha0
        J = self.loss(beta, Xd, y, c)
        self.history_, self.converged_ = [J], False
        for it in range(self.max_iter):
            g = self.gradient(beta, Xd, y, c)
            step = beta - alpha * g
            J_new = self.loss(step, Xd, y, c)
            while J_new > J and alpha > 1e-8:          # overshoot: halve the step and try again
                alpha /= 2
                step = beta - alpha * g
                J_new = self.loss(step, Xd, y, c)
            change = float(np.max(np.abs(step - beta)))
            beta, J = step, J_new
            self.history_.append(J)
            if change < self.tol:
                self.converged_ = True
                break
        self.beta_, self.n_iter_ = beta, it + 1
        return self

    def predict_proba(self, X):
        return sigmoid(self._design(X) @ self.beta_)


def gradient_check(model, X, y, n_checks=30, h=1e-6, seed=SEED):
    """Largest relative gap between backpropagation and centred finite differences, on random weights."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    model.mu_, model.sd_ = X.mean(axis=0), X.std(axis=0) + 1e-12
    Xs, c = model._std(X), class_weights(y)
    rng = np.random.default_rng(seed)
    params = model.init_params(Xs.shape[1], rng)
    _, grads = model.loss_and_grads(params, Xs, y, c)
    worst = 0.0
    for _ in range(n_checks):
        layer, k = int(rng.integers(len(params))), int(rng.integers(2))
        pos = tuple(int(rng.integers(s)) for s in params[layer][k].shape)
        old = params[layer][k][pos]
        params[layer][k][pos] = old + h
        up = model.loss_and_grads(params, Xs, y, c)[0]
        params[layer][k][pos] = old - h
        down = model.loss_and_grads(params, Xs, y, c)[0]
        params[layer][k][pos] = old
        num, ana = (up - down) / (2 * h), grads[layer][k][pos]
        worst = max(worst, abs(num - ana) / max(abs(num) + abs(ana), 1e-8))
    return worst


# ---------------------------------------------------------------- baselines
def always_pass(n):
    """M0: the same score for every run, so it never singles out an onset."""
    return np.zeros(n)


def persistence(feats):
    """M1: 1 when the latest outcome known at creation was a failure.

    On the onset task the true previous run always passed, so persistence can only use what was
    visible at creation: runs_since_fail is 0 when the most recent finished run failed.
    """
    return ((feats['log_runs_since_fail'].to_numpy() == 0) & (feats['never_failed'].to_numpy() == 0)).astype(float)


def prevalence_random(n, seed=SEED):
    """M2: random scores, which is what flagging runs at the base rate amounts to."""
    return np.random.default_rng(seed).random(n)


def random_forest(min_samples_leaf=20, seed=SEED):
    """M4. 300 trees, class-balanced per tree; the leaf size is tuned by cross-validation."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=min_samples_leaf, max_features='sqrt',
                                  class_weight='balanced_subsample', n_jobs=-1, random_state=seed)


def xgboost(max_depth=6, n_estimators=300, learning_rate=0.05, seed=SEED):
    """M5. Gradient-boosted trees; class weights are passed to fit() as sample weights."""
    from xgboost import XGBClassifier
    return XGBClassifier(max_depth=max_depth, n_estimators=n_estimators, learning_rate=learning_rate, subsample=0.8,
                         colsample_bytree=0.8, tree_method='hist', n_jobs=-1, random_state=seed, verbosity=0)
