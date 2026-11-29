"""Addendum A5 (exploratory): SGD-like feedback probability pi_j = min(1, lam |g_j|) for GG-TL at n = 200.

Prints the tuning sweep (validation macro F1 and mean feedback rate per lam, seed 1) and the final comparison
(test macro F1, seeds 1 to 3) of the best-validation lam and the rate-matched lam against GG-TL (Eq. (3)) and no_mag.
Run from the repository root:  python3 analysis/sgd_rule.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments'))
import config as C  # noqa: E402
import es  # noqa: E402
import rev1  # noqa: E402

N = rev1.SGD_N


def test_f1(f):
    d = json.load(open(f))
    e = d['epochs'][d['best_epoch'] - 1]
    return 100 * e['test_f1']


def finals(model_dir, ds, g):
    return np.array([test_f1(rev1.rfile('sgd' if model_dir.startswith('sgd') else 'abl', model_dir, 'final', ds, N, g, s))
                     for s in C.SEEDS])


def gg_finals(ds, g):
    return np.array([test_f1(es.ofile('final', 'gg_lintern', ds, N, g, s)) for s in C.SEEDS])


def cmp(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    sig = '' if t.pvalue >= 0.05 else ('+' if a.mean() > b.mean() else '-')
    return f'{a.mean() - b.mean():+5.1f}{sig:1s}'


print('Tuning sweep, seed 1: validation macro F1 (%) / mean feedback rate')
print('dataset  ' + '  '.join(f'lam={l:<5g}      ' for l in rev1.LAM_GRID) + '  Eq.(3)            no_mag')
for ds in C.DS_ES:
    g = es.best_cfg('gg_lintern', ds, N)
    row = []
    for l in rev1.LAM_GRID:
        f = rev1.rfile('sgd', rev1._lamname(l), 'tune', ds, N, g, 1)
        row.append(f'{100 * es.best_val(f):5.1f} / {rev1._rate(f):.3f}')
    ref = rev1.sgd_ref_files(ds)
    row += [f"{100 * es.best_val(ref[k]):5.1f} / {rev1._rate(ref[k]):.3f}" for k in ('gg_ref', 'nomag_ref')]
    print(f'{ds:8s} ' + '   '.join(row))

print('\nFinal, seeds 1 to 3: test macro F1 (%), difference, + / - significant (Welch, p < 0.05)')
print('dataset  lam_best  SGD_best  vs Eq.(3)  vs no_mag | lam_match  SGD_match  vs no_mag  vs Eq.(3) | Eq.(3)  no_mag')
tot = {'b3': [], 'bn': [], 'mn': [], 'm3': []}
for ds in C.DS_ES:
    g = es.best_cfg('gg_lintern', ds, N)
    lb, lm = rev1.sgd_best(ds), rev1.sgd_match(ds)
    sb, sm = finals(rev1._lamname(lb), ds, g), finals(rev1._lamname(lm), ds, g)
    gg, nm = gg_finals(ds, g), finals('no_mag', ds, g)
    for k, a, b in (('b3', sb, gg), ('bn', sb, nm), ('mn', sm, nm), ('m3', sm, gg)):
        tot[k].append(a.mean() - b.mean())
    print(f'{ds:8s} {lb:7g}   {sb.mean():6.1f}    {cmp(sb, gg)}     {cmp(sb, nm)}  | {lm:7g}   {sm.mean():7.1f}    '
          f'{cmp(sm, nm)}     {cmp(sm, gg)}  | {gg.mean():5.1f}  {nm.mean():5.1f}')
print('mean     ' + '  '.join(f'{k}={np.mean(v):+.2f}' for k, v in tot.items()))
