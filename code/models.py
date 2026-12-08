"""Phase 5: the six models (M0 to M5), in the notation from class.

    p = sigma(X beta)                                   the guess
    J(beta) = (1/n) sum_i c_i [ -y_i log p_i - (1 - y_i) log(1 - p_i) ] + (lambda/2) ||beta||^2
    grad J  = (1/n) X^T [ c * (p - y) ] + lambda * beta
    beta <- beta - alpha * grad J                         full-batch gradient descent (the main method)
    alpha starts at 1.0 (features are standardised) and is halved when a step would raise J.
    Stop when beta barely changes: max |beta(t+1) - beta(t)| < 1e-6, or after 5,000 steps.

The intercept is not penalised. The class weights c make the onsets carry as much of the loss as
all the passing runs together. Newton-Raphson on the same J is the check: the loss is convex, so
both methods must reach the same beta.

M0  always pass           constant score
M1  persistence           score 1 when the latest outcome known at creation is a failure
M2  prevalence            random scores (flags runs at random)
M3  logistic regression   change and trigger features (groups A and B), gradient descent
M4  random forest         groups A, B and C, scikit-learn
M5  logistic regression   groups A, B and C (the proposed model), gradient descent

Run: .venv/bin/python models.py   (fits on the Protocol A development data, writes the checks and the convergence plot)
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


class LogisticRegressionGD:
    """Class-weighted, L2-regularised logistic regression, written by hand in numpy.

    Features are standardised with training statistics. beta[0] is the intercept.
    """

    def __init__(self, lam=1e-3, alpha=1.0, max_iter=5000, tol=1e-6, weighted=True):
        self.lam, self.alpha0, self.max_iter, self.tol, self.weighted = lam, alpha, max_iter, tol, weighted

    # ---- the pieces of the method
    def _design(self, X):
        return np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu_) / self.sd_])

    def loss(self, beta, Xd, y, c):
        p = sigmoid(Xd @ beta)
        eps = 1e-12
        ce = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        return float(np.mean(c * ce) + 0.5 * self.lam * np.sum(beta[1:] ** 2))

    def gradient(self, beta, Xd, y, c):
        p = sigmoid(Xd @ beta)
        g = Xd.T @ (c * (p - y)) / len(y)
        g[1:] += self.lam * beta[1:]
        return g

    def hessian(self, beta, Xd, c):
        p = sigmoid(Xd @ beta)
        H = (Xd * (c * p * (1 - p))[:, None]).T @ Xd / len(Xd)
        H[1:, 1:] += self.lam * np.eye(len(beta) - 1)
        return H

    # ---- training
    def _prepare(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        c = class_weights(y) if self.weighted else np.ones(len(y))
        return self._design(X), y, c

    def fit(self, X, y, beta0=None):
        """Full-batch gradient descent. The step alpha is halved whenever a step would raise J.

        Stops when no element of beta moves by more than tol in one step (the class rule:
        no big difference between beta(t+1) and beta(t)), or after max_iter steps.
        A stop on the change in J alone fires too early: J flattens long before beta settles.
        """
        Xd, y, c = self._prepare(X, y)
        beta = np.zeros(Xd.shape[1]) if beta0 is None else np.asarray(beta0, float).copy()
        alpha, J = self.alpha0, self.loss(beta, Xd, y, c)
        self.history_ = [J]
        self.converged_ = False
        for it in range(self.max_iter):
            step = beta - alpha * self.gradient(beta, Xd, y, c)
            J_new = self.loss(step, Xd, y, c)
            while J_new > J and alpha > 1e-8:          # overshoot: halve the step and try again
                alpha /= 2
                step = beta - alpha * self.gradient(beta, Xd, y, c)
                J_new = self.loss(step, Xd, y, c)
            change = float(np.max(np.abs(step - beta)))
            beta, J = step, J_new
            self.history_.append(J)
            if change < self.tol:
                self.converged_ = True
                break
        self.beta_, self.n_iter_, self.alpha_final_ = beta, it + 1, alpha
        return self

    def fit_newton(self, X, y, max_iter=50, tol=1e-10):
        """Newton-Raphson on the same J: beta <- beta - H^-1 grad J (the check)."""
        Xd, y, c = self._prepare(X, y)
        beta = np.zeros(Xd.shape[1])
        self.history_ = [self.loss(beta, Xd, y, c)]
        for it in range(max_iter):
            step = np.linalg.solve(self.hessian(beta, Xd, c), self.gradient(beta, Xd, y, c))
            beta = beta - step
            self.history_.append(self.loss(beta, Xd, y, c))
            if np.max(np.abs(step)) < tol:
                break
        self.beta_, self.n_iter_, self.converged_ = beta, it + 1, True
        return self

    def predict_proba(self, X):
        return sigmoid(self._design(X) @ self.beta_)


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


def random_forest(seed=SEED):
    """M4. scikit-learn defaults, class-balanced per tree, small leaves pruned for stability."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features='sqrt',
                                  class_weight='balanced_subsample', n_jobs=-1, random_state=seed)


def sklearn_check(X, y, lam):
    """scikit-learn's solver on the same J. Its objective sums the loss, so C = 1 / (n * lambda)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0 / (len(y) * lam), class_weight='balanced', max_iter=10000, tol=1e-10)
    m.fit(sc.transform(X), y)
    return np.concatenate([m.intercept_, m.coef_[0]])


if __name__ == '__main__':
    import json
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from config import RESULTS
    from evaluation import average_precision, precision_at_budget
    from features import A_COLS, B_COLS, C_COLS
    from splits import protocol_a

    LAM = 1e-3  # placeholder; Phase 6 tunes lambda by cross-validation
    d = pd.read_pickle(RESULTS / 'features.pkl')
    d = d[d['eligible']].reset_index(drop=True)
    y = d['y'].to_numpy()
    dev, test, _ = protocol_a(d['created_at'])
    out, curves = {}, {}
    for name, cols in [('M3', A_COLS + B_COLS), ('M5', A_COLS + B_COLS + C_COLS)]:
        X = d[cols].to_numpy()
        gd = LogisticRegressionGD(lam=LAM).fit(X[dev], y[dev])
        nr = LogisticRegressionGD(lam=LAM).fit_newton(X[dev], y[dev])
        sk = sklearn_check(X[dev], y[dev], LAM)
        rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
        s = gd.predict_proba(X[test])
        out[name] = {'features': len(cols), 'gd_iterations': gd.n_iter_, 'gd_converged': gd.converged_,
                     'gd_final_J': gd.history_[-1], 'newton_iterations': nr.n_iter_, 'newton_final_J': nr.history_[-1],
                     'beta_gap_gd_vs_newton': rel(gd.beta_, nr.beta_), 'beta_gap_newton_vs_sklearn': rel(nr.beta_, sk),
                     'test_ap_preview': average_precision(y[test], s)}
        curves[name] = gd.history_
    feats_test = d.iloc[test]
    out['M0_test_ap'] = average_precision(y[test], always_pass(len(test)))
    out['M1_test_ap'] = average_precision(y[test], persistence(feats_test))
    out['M2_test_ap'] = average_precision(y[test], prevalence_random(len(test)))
    rf = random_forest().fit(d[A_COLS + B_COLS + C_COLS].to_numpy()[dev], y[dev])
    s4 = rf.predict_proba(d[A_COLS + B_COLS + C_COLS].to_numpy()[test])[:, 1]
    out['M4_test_ap_preview'] = average_precision(y[test], s4)
    out['M4_precision_top1'] = precision_at_budget(y[test], s4, 0.01)
    out['test_prevalence'] = float(y[test].mean())

    figs = RESULTS / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (name, h), c in zip(curves.items(), ['#9A9A9A', '#1F6BFF']):
        ax.plot(np.arange(len(h)), h, color=c, linewidth=2, label=f'{name} ({len(h) - 1} steps)')
    ax.set_xscale('log'), ax.set_xlabel('Gradient-descent step'), ax.set_ylabel('J(beta), training loss')
    ax.set_title('Convergence of full-batch gradient descent', loc='left')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, color='#E6E6E6', linewidth=0.6), ax.legend(frameon=False)
    fig.tight_layout(), fig.savefig(figs / 'phase5_convergence.png', dpi=200), plt.close(fig)
    (RESULTS / 'phase5_models.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
