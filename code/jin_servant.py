"""A Jin and Servant (ICSE 2020) style first-failure predictor, scored on this project's data and tests.

Their SmartBuildSkip predicts first failures with a random forest, class weight 20:1 in favour of
failures, on four build features: changed source lines (SC), changed files (FC), changed test lines (TC)
and commits since the last build (NC). This dataset has SC and FC only (log_churn, log_files), so the
replica uses those two. It uses no history, as in their design. The paper gives no other forest
settings, so the rest are scikit-learn defaults.

Both of this project's tests are used: Protocol A (time split, final test used once) and Protocol B
(whole repositories held out). M5's numbers are read from the Phase 6 results for comparison.

Run: .venv/bin/python jin_servant.py   (writes results/jin_servant_baseline.json)
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from config import RESULTS, SEED
from evaluation import at_threshold, average_precision, bootstrap_ci, precision_at_budget
from splits import protocol_a, protocol_b

FEATURES = ['log_churn', 'log_files']   # their SC and FC; TC and NC are not in this dataset


def model():
    return RandomForestClassifier(class_weight={0: 1, 1: 20}, random_state=SEED, n_jobs=-1)


def protocol_a_scores(d):
    dev, test, _ = protocol_a(d['created_at'])
    X, y, repo = d[FEATURES].to_numpy(), d['y'].to_numpy(), d['repo'].to_numpy()
    s = model().fit(X[dev], y[dev]).predict_proba(X[test])[:, 1]
    yt = y[test]
    return {'test_runs': int(len(test)), 'onsets': int(yt.sum()), 'prevalence': float(yt.mean()),
            'ap': average_precision(yt, s), 'ap_ci_by_repository': bootstrap_ci(yt, s, average_precision, groups=repo[test]),
            'precision_top1': precision_at_budget(yt, s, 0.01), 'precision_top5': precision_at_budget(yt, s, 0.05),
            'their_operating_point_0.5': at_threshold(yt, s, 0.5)}


def protocol_b_mean_ap(d):
    X, y = d[FEATURES].to_numpy(), d['y'].to_numpy()
    aps = [average_precision(y[te], model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
           for tr, te in protocol_b(d['repo'].to_numpy())]
    return float(np.mean(aps))


if __name__ == '__main__':
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    a = protocol_a_scores(d)
    m5 = json.loads((RESULTS / 'phase6_protocol_a.json').read_text())['models']['M5']
    b5 = json.loads((RESULTS / 'phase6_protocol_b.json').read_text())
    out = {'features': FEATURES, 'protocol_a': a, 'protocol_b_mean_ap': protocol_b_mean_ap(d),
           'm5_protocol_a': {k: m5[k] for k in ('ap', 'ap_ci_by_repository', 'precision_top1', 'precision_top5')},
           'm5_protocol_b_mean_ap': b5['summary']['M5']['mean_ap']}
    (RESULTS / 'jin_servant_baseline.json').write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
