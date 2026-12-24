"""Which experiments does each selection strategy pick, and why does it matter?

Uses the picks recorded by uncertainty_active_learning.py, after one third of each
target phase diagram has been acquired. Distances are in standardised
(log concentration, log core length), the only two conditions that vary in a case.

  A  Pick properties, against 5000 random sets of the same size (no refitting).
  B  Chasing: does acquiring one point raise uncertainty next to that point? With
     bootstrapping, a new point is in only ~63% of the resamples, so members with
     and without it may disagree about its neighbours.
  C  Which properties of a set predict error? Random sets only, so the answer does
     not depend on the strategies being compared.

    python uncertainty_picks.py fit --jobs 6
    python uncertainty_picks.py analyse
    python uncertainty_picks.py compare    # with vs without resampling of members
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from common import OUTPUTPATH
from modules.uncertainty import ChainEnsemble, decompose, entropy_bits, losses
from uncertainty_active_learning import CASES, STRATEGIES, X, Y, out_dir
from uncertainty_evaluation import FIGS, boundary_fraction

LEAF = 2
NAMES = list(CASES)
CHASE = os.path.join(OUTPUTPATH, 'uq_picks_chasing.csv')
SETS = os.path.join(OUTPUTPATH, 'uq_picks_random_sets.csv')
PROPS = ['gap', 'spacing', 'boundary', 'mismatch']


class Case:
    def __init__(self, name):
        self.idx = np.where(CASES[name])[0]
        self.rest = np.where(~CASES[name])[0]
        self.n = len(self.idx)
        self.k = round(self.n / 3)
        z = np.log(X[['conc', 'dp_core']].values[self.idx].astype(float))
        z = (z - z.mean(0)) / z.std(0)
        self.d = np.linalg.norm(z[:, None] - z[None], axis=2)
        self.phase = pd.factorize(pd.Series(list(map(tuple, Y.values[self.idx]))))[0]
        self.boundary = boundary_fraction()[self.idx]
        assert not np.isnan(self.boundary).any()
        self.freq = np.bincount(self.phase) / self.n

    def props(self, s):
        """s: positions of the acquired points within the case."""
        s = np.asarray(s)
        among = self.d[np.ix_(s, s)] + np.diag(np.full(len(s), np.inf))
        got = np.bincount(self.phase[s], minlength=len(self.freq))
        return dict(gap=self.d[:, s].min(axis=1).mean(),        # diagram left uncovered
                    spacing=among.min(axis=1).mean(),           # low = clustered picks
                    boundary=self.boundary[s].mean(),
                    mismatch=abs(got / len(s) - self.freq).sum() / 2,   # phase mix vs diagram
                    phases=(got > 0).sum() / len(self.freq))


def group_mi(q, inbag):
    """Bits of disagreement explained by whether a member saw the point."""
    w = inbag.mean()
    return (entropy_bits(q.mean(0)) - w * entropy_bits(q[inbag].mean(0))
            - (1 - w) * entropy_bits(q[~inbag].mean(0)))


def job(task):
    kind, name, i = task
    c = Case(name)
    x, y = X.values.astype(float), Y.values
    if kind == 'chase':
        seed = 1000 + i % 3
        base = decompose(ChainEnsemble(50, 25, LEAF, seed).fit(x[c.rest], y[c.rest]).member_probs(x[c.idx]))
        train = np.append(c.rest, c.idx[i])
        q = ChainEnsemble(50, 25, LEAF, seed).fit(x[train], y[train]).member_probs(x[c.idx])
        new = decompose(q)
        n = len(train)
        # Same resamples as ChainEnsemble.fit draws.
        inbag = np.array([(np.random.RandomState([seed, m]).randint(0, n, n) == n - 1).any() for m in range(50)])
        rng = np.random.RandomState(i)
        null = np.mean([group_mi(q, rng.permutation(inbag)) for _ in range(50)], axis=0)
        r = pd.DataFrame(dict(case=name, added=i, point=range(c.n), dist=c.d[i],
                              d_total=new[0] - base[0], d_aleatoric=new[1] - base[1],
                              d_epistemic=new[2] - base[2], epistemic=new[2],
                              seen_mi=group_mi(q, inbag) - null))
        return r[r.point != i]
    s = np.random.RandomState(5000 + i).choice(c.n, c.k, replace=False)
    train = np.append(c.rest, c.idx[s])
    p = ChainEnsemble(20, 25, LEAF, 1000 + i).fit(x[train], y[train]).predict_full_proba(x[c.idx])
    err = losses(p, y[c.idx])[0]
    return pd.DataFrame([dict(case=name, set=i, full_error=err.mean(),
                              holdout_error=np.delete(err, s).mean(), **c.props(s))])


def fit(a):
    chase = [('chase', n, i) for n in NAMES for i in range(Case(n).n)]
    sets = [('set', n, i) for n in NAMES for i in range(a.sets)]
    with ProcessPoolExecutor(a.jobs) as pool:
        out = list(pool.map(job, chase + sets))
    pd.concat(out[:len(chase)]).to_csv(CHASE, index=False)
    pd.concat(out[len(chase):]).to_csv(SETS, index=False)


def picks(leaf, name, strategy, seed):
    f = os.path.join(out_dir(leaf), f'{name}__{strategy}__{seed}.csv')
    a = pd.read_csv(f).acquired.dropna().astype(int).values
    return np.searchsorted(Case_[name].idx, a)


Case_ = {}


def analyse(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Case_.update({n: Case(n) for n in NAMES})
    seeds = range(1000, 1010)
    rng = np.random.RandomState(0)

    rows, raw = [], []
    for name, c in Case_.items():
        null = pd.DataFrame([c.props(rng.choice(c.n, c.k, replace=False)) for _ in range(5000)])
        for leaf in (2, 5):
            for s in STRATEGIES:
                pr = []
                for seed in seeds:
                    p = picks(leaf, name, s, seed)
                    # Step to the nearest acquired point, relative to a random pool candidate.
                    step = []
                    for m in range(1, c.k):
                        near = c.d[:, p[:m]].min(axis=1)
                        step.append(near[p[m]] / np.delete(near, p[:m]).mean())
                    pr.append(dict(c.props(p[:c.k]), step=np.mean(step)))
                    raw.append(dict(leaf=leaf, case=name, strategy=s, seed=seed, **pr[-1]))
                m = pd.DataFrame(pr).mean()
                for prop in null.columns:
                    rows.append(dict(leaf=leaf, case=name, k=c.k, strategy=s, prop=prop, value=m[prop],
                                     random_sets=null[prop].mean(), pctile=100 * (
                                         (null[prop] < m[prop]).mean() + (null[prop] == m[prop]).mean() / 2)))
    raw = pd.DataFrame(raw)
    raw.to_csv(os.path.join(OUTPUTPATH, 'uq_picks_runs.csv'), index=False)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUTPUTPATH, 'uq_picks_properties.csv'), index=False)
    print('=== A: mean over 10 seeds after 1/3 acquired ===')
    print(raw.groupby(['leaf', 'case', 'strategy'])[PROPS + ['phases', 'step']].mean().round(2).to_string())
    print('\nrandom sets of the same size, mean')
    print(t.pivot_table(index='case', columns='prop', values='random_sets').round(2).to_string())
    print('\npercentile among random sets')
    print(t.pivot_table(index=['leaf', 'case', 'strategy'], columns='prop', values='pctile').round(0).to_string())

    ch = pd.read_csv(CHASE)
    ch['zone'] = pd.cut(ch.dist, [-1, 0.5, 1, 1.5, 2, 99], labels=['<0.5', '0.5-1', '1-1.5', '1.5-2', '>2'])
    print('\n=== B: change after acquiring one point, by distance to it (bits) ===')
    cols = ['d_total', 'd_aleatoric', 'd_epistemic', 'seen_mi']
    print(ch.groupby(['case', 'zone'])[cols + ['epistemic']].mean().round(3)
          .join(ch.groupby(['case', 'zone']).size().rename('n')).to_string())
    for name, g in ch.groupby('case'):
        r = pd.DataFrame({v: [spearmanr(h.dist, h[v])[0] for _, h in g.groupby('added')] for v in cols})
        print(name, 'rho(distance, .), mean over added points and share negative:',
              {v: (round(r[v].mean(), 2), round((r[v] < 0).mean(), 2)) for v in cols})

    st = pd.read_csv(SETS)
    print('\n=== C: random sets, Spearman with error ===')
    print(pd.DataFrame([dict(case=n, outcome=o, n=len(g), **{p: spearmanr(g[p], g[o])[0] for p in PROPS})
                        for n, g in st.groupby('case') for o in ['full_error', 'holdout_error']]).round(2).to_string(index=False))
    z = st.copy()
    num = PROPS + ['full_error', 'holdout_error']
    z[num] = st.groupby('case')[num].transform(lambda v: (v - v.mean()) / v.std())
    for o in ['full_error', 'holdout_error']:
        def ols(d):
            return np.linalg.lstsq(d[PROPS].values, d[o].values, rcond=None)[0]
        b = ols(z)
        bs = np.array([ols(z.sample(frac=1, replace=True, random_state=i)) for i in range(1000)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        r2 = 1 - ((z[o] - z[PROPS].values @ b) ** 2).sum() / (z[o] ** 2).sum()
        print(f'{o}: joint standardised effects, R2={r2:.2f}', {p: f'{x:+.2f} [{l:+.2f},{h:+.2f}]' for p, x, l, h in zip(PROPS, b, lo, hi)})

    # Share of seeds that picked each point in the first third, drawn on the diagram.
    fig, ax = plt.subplots(3, 3, figsize=(12.5, 10.5), sharex='col', sharey='col')
    for j, (name, c) in enumerate(Case_.items()):
        conc, dp = X['conc'].values[c.idx], X['dp_core'].values[c.idx]
        lab = [''.join(n[0].upper() for n, v in zip(Y.columns, r) if v) for r in Y.values[c.idx]]
        for i, s in enumerate(STRATEGIES):
            share = np.zeros(c.n)
            for seed in seeds:
                share[picks(LEAF, name, s, seed)[:c.k]] += 1 / len(seeds)
            q = ax[i, j]
            h = q.scatter(conc, dp, c=share, cmap='Blues', vmin=0, vmax=1, s=290, edgecolor='#555555', lw=0.7)
            for u, v, l, w in zip(conc, dp, lab, share):
                q.text(u, v, l, ha='center', va='center', fontsize=6.5, color='white' if w > 0.55 else '#222222')
            q.set_yscale('log'); q.minorticks_off(); q.margins(0.12)
            ticks = [30, 50, 75, 110] if name == 'MEMA_GMA' else [50, 100, 200, 300, 500]
            q.set_yticks([v for v in ticks if dp.min() * .9 <= v <= dp.max() * 1.1])
            q.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            if i == 0:
                q.set_title(f"{name.replace('_', ' / ')} (first {c.k} of {c.n})")
            if i == 2:
                q.set_xlabel('concentration (wt%)')
            if j == 0:
                q.set_ylabel(f'{s}\ncore length (DP)')
    fig.colorbar(h, ax=ax, label='share of 10 seeds that picked the point', shrink=0.6)
    fig.savefig(os.path.join(FIGS, 'uq_picks.png'), dpi=150, bbox_inches='tight')


def compare(a):
    """Does epistemic selection improve when every member sees every new point?"""
    Case_.update({n: Case(n) for n in NAMES})
    seeds, rows, sets = range(1000, 1010), [], {}
    tags = {'resampled': f'{LEAF}', 'not resampled': f'{LEAF}_noresample'}
    for mode, tag in tags.items():
        for name, c in Case_.items():
            for s in STRATEGIES:
                for seed in seeds:
                    d = pd.read_csv(os.path.join(out_dir(tag), f'{name}__{s}__{seed}.csv'))
                    p = picks(tag, name, s, seed)
                    sets[mode, name, s, seed] = set(p[:c.k])
                    near = [c.d[:, p[:m]].min(axis=1) for m in range(1, c.k)]
                    step = np.mean([v[p[m]] / np.delete(v, p[:m]).mean() for m, v in enumerate(near, 1)])
                    rows.append(dict(mode=mode, case=name, strategy=s, seed=seed, step=step,
                                     ens=d.ens_full_error.mean(), ens_holdout=d.ens_holdout_error.mean(),
                                     rf=d.rf_full_error.mean(), rf_holdout=d.rf_holdout_error.mean(),
                                     **c.props(p[:c.k])))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUTPUTPATH, 'uq_noresample_runs.csv'), index=False)
    m = ['ens', 'ens_holdout', 'rf', 'rf_holdout', 'step', 'phases', 'mismatch']
    print(t.groupby(['case', 'strategy', 'mode'])[m].mean().round(3).to_string())

    out = []
    w = t.set_index(['mode', 'case', 'strategy', 'seed']).sort_index()
    get = lambda mode, name, s, o: w.loc[(mode, name, s), o]
    for o in ['ens', 'ens_holdout', 'rf', 'rf_holdout']:
        for name in NAMES:
            e = {(mo, s): get(mo, name, s, o) for mo in tags for s in STRATEGIES}
            n, b = 'not resampled', 'resampled'
            for label, diff in [
                    ('epistemic: not resampled - resampled', e[n, 'epistemic'] - e[b, 'epistemic']),
                    ('gap to total: change', (e[n, 'epistemic'] - e[n, 'total']) - (e[b, 'epistemic'] - e[b, 'total'])),
                    ('not resampled: epistemic - total', e[n, 'epistemic'] - e[n, 'total']),
                    ('not resampled: epistemic - random', e[n, 'epistemic'] - e[n, 'random']),
                    ('not resampled: total - random', e[n, 'total'] - e[n, 'random'])]:
                out.append(dict(error=o, comparison=label, case=name, diff=diff.mean(),
                                seeds_lower=int((diff < 0).sum()), p=wilcoxon(diff)[1]))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(OUTPUTPATH, 'uq_noresample_comparisons.csv'), index=False)
    print('\npaired on seed (Wilcoxon); negative favours the first term')
    print(out.round(4).to_string(index=False))

    print('\nmean overlap of picks between pairs of seeds (chance = k/n)')
    for name, c in Case_.items():
        for s in STRATEGIES:
            print(name, s, {mo: round(np.mean([len(sets[mo, name, s, i] & sets[mo, name, s, j]) / c.k
                                               for i in seeds for j in seeds if i < j]), 2) for mo in tags},
                  'chance', round(c.k / c.n, 2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'analyse', 'compare'])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--sets', type=int, default=100)
    a = ap.parse_args()
    {'fit': fit, 'analyse': analyse, 'compare': compare}[a.cmd](a)
