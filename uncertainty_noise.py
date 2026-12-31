"""Does epistemic selection beat total selection when some lab results are wrong?

Theory favours epistemic here: a noisy region should look aleatoric, so epistemic
selection should avoid it while total selection is drawn to it. Uses the runs of

    python uncertainty_active_learning.py run --leaf 2 --trees T --noise 0.5 --seeds S

Decided before the runs:
  primary outcome   phase error against the true phases, averaged over the learning
                    curve, ensemble as the model; epistemic - total, paired on seed
  epistemic "wins"  if it is lower with p < 0.05 in at least two of the three cases
  mechanism         share of picks in the noisy region during the first third
  effect of noise   change in the epistemic - total gap against the noise-free runs

    python uncertainty_noise.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import OUTPUTPATH
from uncertainty_active_learning import CASES, STRATEGIES, out_dir

LEAF, NOISE = 2, 50
ERRORS = ['ens', 'ens_holdout', 'rf', 'rf_holdout']


def load(tag):
    d = out_dir(tag)
    if not os.path.isdir(d):
        return None
    rows = []
    for f in sorted(os.listdir(d)):
        if not f.endswith('.csv'):
            continue
        r = pd.read_csv(os.path.join(d, f))
        k = round(len(r) / 3)                       # rounds 0..n-1, so len(r) = pool size
        e = dict(case=r.case[0], strategy=r.strategy[0], seed=r.seed[0],
                 ens=r.ens_full_error.mean(), ens_holdout=r.ens_holdout_error.mean(),
                 rf=r.rf_full_error.mean(), rf_holdout=r.rf_holdout_error.mean())
        if 'in_region' in r:
            first = r.iloc[:k]
            e.update(region_picks=first.in_region.astype(float).mean(), wrong_picks=first.wrong.astype(float).mean())
            for part in ['total', 'aleatoric', 'epistemic']:    # noisy minus clean, middle third
                mid = r.iloc[k:2 * k]
                e[f'contrast_{part}'] = (mid[f'noisy_{part}'] - mid[f'clean_{part}']).mean()
        rows.append(e)
    return pd.DataFrame(rows).set_index(['case', 'strategy', 'seed']).sort_index()


def test(diff):
    diff = diff.dropna()
    return dict(diff=diff.mean(), n=len(diff), seeds_lower=int((diff < 0).sum()),
                p=1.0 if np.allclose(diff, 0) else wilcoxon(diff)[1])


def main():
    means, out = [], []
    for trees in (1, 5, 25):
        base = f'{LEAF}' + ('' if trees == 25 else f'_trees{trees}')
        clean, noisy = load(base), load(f'{base}_noise{NOISE}')
        if noisy is None:
            continue
        means.append(noisy.groupby(['case', 'strategy']).mean().assign(trees=trees).reset_index())
        for case in CASES:
            for o in ERRORS + ['region_picks']:
                v = {s: noisy.loc[(case, s), o] for s in STRATEGIES}
                for a, b in [('epistemic', 'total'), ('epistemic', 'random'), ('total', 'random')]:
                    out.append(dict(trees=trees, outcome=o, case=case, comparison=f'{a} - {b}', **test(v[a] - v[b])))
                if o in ERRORS:
                    c = {s: clean.loc[(case, s), o] for s in STRATEGIES}
                    out.append(dict(trees=trees, outcome=o, case=case, comparison='gap epistemic - total: noisy - clean',
                                    **test((v['epistemic'] - v['total']) - (c['epistemic'] - c['total']))))
                    for s in STRATEGIES:
                        out.append(dict(trees=trees, outcome=o, case=case, comparison=f'{s}: noisy - clean', **test(v[s] - c[s])))
    means = pd.concat(means).set_index(['trees', 'case', 'strategy']).drop(columns='seed', errors='ignore')
    out = pd.DataFrame(out)
    means.to_csv(os.path.join(OUTPUTPATH, 'uq_noise_means.csv'))
    out.to_csv(os.path.join(OUTPUTPATH, 'uq_noise_comparisons.csv'), index=False)
    print(means.round(3).to_string())
    for o in ERRORS + ['region_picks']:
        print(f'\n=== {o} ===\n' + out[out.outcome == o].drop(columns='outcome').round(4).to_string(index=False))


if __name__ == '__main__':
    main()
