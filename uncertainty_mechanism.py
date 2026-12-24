"""Why does epistemic uncertainty miss new monomers? Tests of the explanation that
tree members agree on unfamiliar inputs because trees cannot see distance.

  A  distance    across held-out pairs, is uncertainty related to distance from training?
  B  agreement   do members agree less on a point when its monomer pair is held out?
  C  stress      move monomer descriptors ever further out: does uncertainty respond?
  D  control     same resamples and split, logistic regression members instead of trees

    python uncertainty_mechanism.py fit --jobs 6
    python uncertainty_mechanism.py analyse
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression

import data
from common import OUTPUTPATH
from modules.uncertainty import ChainEnsemble, decompose, losses
from uncertainty_evaluation import FIGS, GROUPS, REGIMES, X, Y, folds

MONOMER = [c for c in X.columns if c.startswith('mon_') or c.startswith('clogp_')]
MCOL = [X.columns.get_loc(c) for c in MONOMER]
SCALES = [1, 1.5, 2, 3, 5, 10, 20]
PARTS = ['total', 'aleatoric', 'epistemic']


class _LogisticLink:
    def __init__(self, x, y):
        self.constant = float(y[0]) if (y == y[0]).all() else None
        if self.constant is None:
            self.mu, sd = x.mean(0), x.std(0)
            self.sd = np.where(sd > 0, sd, 1)
            self.lr = LogisticRegression(C=1.0, max_iter=2000).fit((x - self.mu) / self.sd, y)

    def p1(self, x):
        if self.constant is not None:
            return np.full(len(x), self.constant)
        return self.lr.predict_proba((x - self.mu) / self.sd)[:, 1]


class LogisticEnsemble(ChainEnsemble):
    """ChainEnsemble with identical resamples but logistic regression links."""

    def fit(self, x, y):
        n, self.r_ = y.shape
        self.members_ = []
        for m in range(self.n_members):
            idx = np.random.RandomState([self.seed, m]).randint(0, n, n)
            xb, yb = x[idx], y[idx]
            self.members_.append([_LogisticLink(np.column_stack([xb, yb[:, :i]]), yb[:, i])
                                  for i in range(self.r_)])
        return self


def run_fold(task):
    warnings.filterwarnings('ignore')
    regime, f, leaf = task
    train, test = folds(regime)[f]
    x, y = X.values.astype(float), Y.values
    mu, sd = x[train].mean(0), x[train].std(0)
    sd = np.where(sd > 0, sd, 1)
    z = (x - mu) / sd
    nearest = lambda cols: np.sqrt(((z[test][:, None, cols] - z[train][None][:, :, cols]) ** 2)
                                   .sum(2)).min(1)
    base = dict(regime=regime, fold=f, point=test, group=GROUPS[test],
                dist_monomer=nearest(MCOL), dist_all=nearest(list(range(x.shape[1]))))
    out, stress = [], []
    for name, ens in [('trees', ChainEnsemble(50, 25, leaf, 1000)),
                      ('logistic', LogisticEnsemble(50, seed=1000))]:
        ens.fit(x[train], y[train])
        q = ens.member_probs(x[test])
        t, a, e = decompose(q)
        votes = q.argmax(2)
        agree = np.array([np.bincount(v).max() for v in votes.T]) / len(votes)
        out.append(pd.DataFrame(dict(base, model=name, total=t, aleatoric=a, epistemic=e,
                                     agreement=agree, error=losses(q.mean(0), y[test])[0])))
        if regime == 'extrapolation':
            for s in SCALES:
                xs = x[test].copy()
                xs[:, MCOL] = mu[MCOL] + s * (xs[:, MCOL] - mu[MCOL])
                t, a, e = decompose(ens.member_probs(xs))
                stress.append(dict(model=name, fold=f, scale=s, total=t.mean(),
                                   aleatoric=a.mean(), epistemic=e.mean()))
    return pd.concat(out), pd.DataFrame(stress)


def fit(a):
    tasks = [(r, f, a.leaf) for r in REGIMES for f in range(len(folds(r)))]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run_fold, tasks))
    pd.concat([r[0] for r in res]).to_csv(os.path.join(OUTPUTPATH, 'uq_mech_points.csv'), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(OUTPUTPATH, 'uq_mech_stress.csv'), index=False)


def analyse(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(OUTPUTPATH, 'uq_mech_points.csv'))
    st = pd.read_csv(os.path.join(OUTPUTPATH, 'uq_mech_stress.csv'))
    rng = np.random.RandomState(0)

    print('=== A: held-out pairs, Spearman with distance to nearest training point (pair means) ===')
    rows = []
    for model in ['trees', 'logistic']:
        g = df[(df.model == model) & (df.regime == 'extrapolation')].groupby('group').mean()
        for dist in ['dist_monomer', 'dist_all']:
            for s in PARTS + ['agreement', 'error']:
                r, p = spearmanr(g[dist], g[s])
                bs = []
                for _ in range(1000):
                    i = rng.randint(0, len(g), len(g))
                    bs.append(spearmanr(g[dist].values[i], g[s].values[i])[0])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append(dict(model=model, distance=dist, quantity=s, n=len(g), rho=r, lo=lo, hi=hi, p=p))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUTPUTPATH, 'uq_mech_distance.csv'), index=False)
    print(A.round(3).to_string(index=False))

    print('\n=== B and D: same points, pair seen vs held out ===')
    rows = []
    for model in ['trees', 'logistic']:
        d = df[df.model == model]
        new = d[d.regime == 'extrapolation'].set_index('point')
        seen = d[d.regime == 'interpolation'].set_index('point').loc[new.index]
        for s in PARTS + ['agreement', 'error']:
            diff = (new[s] - seen[s]).groupby(new.group).mean()
            rows.append(dict(model=model, quantity=s, seen=seen[s].mean(), new=new[s].mean(),
                             pairs_up=int((diff > 0).sum()), pairs_down=int((diff < 0).sum()),
                             p=wilcoxon(diff)[1]))
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(OUTPUTPATH, 'uq_mech_seen_vs_new.csv'), index=False)
    print(B.round(4).to_string(index=False))

    print('\n=== C: monomer descriptors scaled away from the training mean (mean over 29 pairs) ===')
    C = st.groupby(['model', 'scale'])[PARTS].mean()
    print(C.round(4).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    col = {'trees': '#0072B2', 'logistic': '#D55E00'}
    for m in col:
        g = df[(df.model == m) & (df.regime == 'extrapolation')].groupby('group').mean()
        ax[0].scatter(g.dist_monomer, g.epistemic, color=col[m], label=m, s=24)
        b = B[(B.model == m) & (B.quantity == 'epistemic')].iloc[0]
        ax[1].plot([0, 1], [b.seen, b.new], 'o-', color=col[m], label=m)
        c = C.loc[m]
        ax[2].plot(c.index, c.epistemic, 'o-', color=col[m], label=m)
    ax[0].set(xlabel='distance to nearest training monomers', ylabel='epistemic (bits)',
              title='Held-out monomer pairs')
    ax[1].set(xticks=[0, 1], xlim=(-0.3, 1.3), ylim=(0, None), ylabel='epistemic (bits)',
              title='Same points, pair seen or held out')
    ax[1].set_xticklabels(['seen', 'held out'])
    ax[2].set(xscale='log', ylim=(0, None), xlabel='monomer descriptors scaled by',
              ylabel='epistemic (bits)', title='Moving away from the training data')
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'uq_mechanism.png'), dpi=160)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'analyse'])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--leaf', type=int, default=2)
    a = ap.parse_args()
    fit(a) if a.cmd == 'fit' else analyse(a)
