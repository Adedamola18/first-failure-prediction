"""A two-feature version of the Jin and Servant (ICSE 2020) first-failure predictor, scored on this project's data and tests.

Their SmartBuildSkip predicts first failures with a random forest, class weight 20:1 in favour of
failures, on four build features: changed source lines (SC), changed files (FC), changed test lines (TC)
and commits since the last build (NC). This dataset has SC and FC only (log_churn, log_files), so the
replica uses those two. It uses no history, as in their design. The paper gives no other forest
settings, so the rest are scikit-learn defaults.

It is not their full SmartBuildSkip: it has two of their four features and none of their skipping rules.
It is scored with this project's protocol: grouped 5-fold cross-validation by repository over all
eligible runs. Its alarm threshold is chosen inside each fold like the other models' (highest F1 on the
pooled inner validation scores); their own 0.5 cut-off is reported as well. The final model's numbers are read from results/cv_results.json for comparison.

Run: .venv/bin/python jin_servant.py   (writes results/jin_servant_baseline.json)
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from config import RESULTS, SEED
from evaluation import at_threshold, average_precision, bootstrap_ci, precision_at_budget, threshold_max_f1
from splits import protocol_b, protocol_b_inner

FEATURES = ['log_churn', 'log_files']   # their SC and FC; TC and NC are not in this dataset


def model():
    return RandomForestClassifier(class_weight={0: 1, 1: 20}, random_state=SEED, n_jobs=-1)


def cv_scores(d):
    X, y, repo = d[FEATURES].to_numpy(), d['y'].to_numpy(), d['repo'].to_numpy()
    s, aps, flag = np.zeros(len(y)), [], np.zeros(len(y), bool)
    for tr, te in protocol_b(repo):
        vidx, vs = [], []
        for itr, iva in protocol_b_inner(tr, repo, n_folds=3):     # threshold chosen on the training projects only
            vidx.append(iva), vs.append(model().fit(X[itr], y[itr]).predict_proba(X[iva])[:, 1])
        thr = threshold_max_f1(y[np.concatenate(vidx)], np.concatenate(vs))
        s[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        flag[te] = s[te] >= thr
        aps.append(average_precision(y[te], s[te]))
    tp = int((flag & (y == 1)).sum())
    return {'runs': int(len(y)), 'onsets': int(y.sum()), 'prevalence': float(y.mean()), 'mean_ap': float(np.mean(aps)),
            'pooled_ap': average_precision(y, s), 'pooled_ap_ci_by_repository': bootstrap_ci(y, s, average_precision, groups=repo),
            'precision_top1': precision_at_budget(y, s, 0.01), 'precision_top5': precision_at_budget(y, s, 0.05),
            'their_operating_point_0.5': at_threshold(y, s, 0.5),
            'tuned_threshold': {'flagged': int(flag.sum()), 'caught': tp, 'precision': tp / max(int(flag.sum()), 1), 'recall': tp / int(y.sum())}}


if __name__ == '__main__':
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    cv = json.loads((RESULTS / 'cv_results.json').read_text())
    fm = cv['summary'][cv['final_model']]
    out = {'features': FEATURES, 'jin_servant': cv_scores(d), 'final_model': cv['final_model'],
           'final_model_scores': {k: fm[k] for k in ('mean_ap', 'pooled_ap', 'pooled_ap_ci_by_repository', 'precision_top1', 'precision_top5')}}
    (RESULTS / 'jin_servant_baseline.json').write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
