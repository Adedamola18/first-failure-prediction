"""Rebuild the eligible set (runs whose predecessor in the same workflow passed) and print the figures used in Deliverable 2."""
import csv, sys, json
from collections import defaultdict
csv.field_size_limit(sys.maxsize)
SRC = '/Users/macbook/Downloads/final_research_dataset_MASTER.csv'

def load():
    rows = csv.DictReader(open(SRC, newline='', encoding='utf-8', errors='replace'))
    return [r for r in rows if r['workflow_id'].strip() and r['conclusion'] in ('success', 'failure')]

def sequences(pf):
    by = defaultdict(list)
    for r in pf:
        by[r['workflow_id']].append(r)
    for runs in by.values():
        runs.sort(key=lambda r: (r['run_started_at'], float(r['run_number'] or 0)))
    return by

if __name__ == '__main__':
    pf = load()
    by = sequences(pf)
    elig = onsets = 0; rep = defaultdict(lambda: [0, 0]); streaks = single = 0
    pers_ok = pers_n = 0; after_fail = [0, 0]; same = 0
    for runs in by.values():
        for i, r in enumerate(runs):
            fail = r['conclusion'] == 'failure'
            if fail and (i == 0 or runs[i-1]['conclusion'] == 'success'):
                streaks += 1
                single += (i + 1 == len(runs) or runs[i+1]['conclusion'] == 'success')
            if i == 0: continue
            prev = runs[i-1]['conclusion'] == 'failure'
            pers_n += 1; pers_ok += prev == fail
            if prev:
                after_fail[0] += 1; after_fail[1] += fail
                continue
            elig += 1; onsets += fail; rep[r['repo']][0] += 1; rep[r['repo']][1] += fail
            same += fail and r['head_sha'] == runs[i-1]['head_sha']
    print('workflows (pass/fail)', len(by), 'eligible', elig, 'onsets', onsets, 'prev %.4f' % (onsets/elig))
    print('always-pass acc %.3f' % (1 - sum(r['conclusion']=='failure' for r in pf)/len(pf)), 'persistence acc %.3f' % (pers_ok/pers_n))
    print('P(fail|prev fail) %.3f' % (after_fail[1]/after_fail[0]), 'streaks', streaks, 'single %.2f' % (single/streaks), 'same-commit onsets %.2f' % (same/onsets))
    big = sorted(((v[1]/v[0], k, v[0]) for k, v in rep.items() if v[0] >= 500), reverse=True)
    print('repos >=500 eligible:', len(big), 'max %.3f min %.3f' % (big[0][0], big[-1][0]))
    json.dump([{'repo': k, 'eligible': n, 'onset_rate': rate} for rate, k, n in big], open('figures/onset_by_repo.json', 'w'), indent=1)
