"""Do wrong labels raise aleatoric or epistemic uncertainty in the noisy region?

Trains two ensembles on the same recipes (half the target diagram, chosen at random),
one with the true phases and one with the returned phases, and compares uncertainty on
the remaining recipes. Any difference is caused by the wrong labels alone.

    python uncertainty_noise_twins.py
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import OUTPUTPATH
from modules.uncertainty import ChainEnsemble, decompose
from uncertainty_active_learning import CASES, X, Y, corrupt

PARTS = ['total', 'aleatoric', 'epistemic']


def one(task):
    case, trees, seed = task
    x, y = X.values.astype(float), Y.values
    target = np.where(CASES[case])[0]
    returned = y.copy()
    returned[target], region, wrong = corrupt(target, seed, 0.5)
    known = np.zeros(len(target), bool)
    known[np.random.RandomState([seed, 5]).permutation(len(target))[:len(target) // 2]] = True
    train = np.r_[np.where(~CASES[case])[0], target[known]]
    u = [decompose(ChainEnsemble(50, trees, 2, seed).fit(x[train], lab[train]).member_probs(x[target]))
         for lab in (y, returned)]
    row = dict(case=case, trees=trees, seed=seed, wrong_known=(wrong & known).sum())
    for i, part in enumerate(PARTS):
        for name, area in [('noisy', region), ('clean', ~region)]:
            at = ~known & area
            for lab, v in zip(['true', 'returned'], u):
                row[f'{part}_{name}_{lab}'] = v[i][at].mean() if at.any() else np.nan
    return row


if __name__ == '__main__':
    tasks = [(c, t, s) for t in (25, 5, 1) for c in CASES for s in range(1000, 1020 if t < 25 else 1010)]
    with ProcessPoolExecutor(6) as pool:
        d = pd.DataFrame(pool.map(one, tasks))
    d.to_csv(os.path.join(OUTPUTPATH, 'uq_noise_twins.csv'), index=False)
    d = d[d.wrong_known > 0]                # without a wrong label the twins are identical
    for (trees, case), g in d.groupby(['trees', 'case']):
        for area in ['noisy', 'clean']:
            for part in PARTS:
                a, b = g[f'{part}_{area}_true'], g[f'{part}_{area}_returned']
                diff = (b - a).dropna()
                print(f'{trees:>2} {case:<10} {area} {part:<9} true {a.mean():.3f} returned {b.mean():.3f} '
                      f'diff {diff.mean():+.3f} up {(diff > 0).sum()}/{len(diff)} p={wilcoxon(diff)[1]:.4f}')
