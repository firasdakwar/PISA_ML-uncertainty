"""Active learning (paper Fig. 8) with random, total-entropy and epistemic selection.

The 50-chain ensemble both scores candidates and is evaluated. All strategies share
the same initial model for a given seed, so comparisons are paired on seed. The
paper's single random forest chain is also evaluated on the same acquired points.

Two error measures, because one alone can mislead:
  full     all target points, including acquired ones (the paper's measure)
  holdout  only points not yet acquired

    python uncertainty_active_learning.py run --leaf 5 --seeds 10 --jobs 6
    python uncertainty_active_learning.py analyse --leaf 5

Finished runs are kept in output/uq_al_leaf<L>/ and skipped on restart.

--no-resample trains every member on all the data, so each one sees every acquired
point. Members then differ only through the forests' own randomness (each tree still
bootstraps). Outputs get the suffix _noresample. --trees T other than 25 adds _treesT.

--noise P simulates wrong lab results. In one connected third of each target diagram,
placed at random per seed, an acquired experiment returns a wrong phase with
probability P; elsewhere it is always right (so P = 0.5 makes about 17% of recipes
wrong). Models train on the returned phase and are scored against the true one. All
strategies face the same errors for a given seed. Outputs get the suffix _noise<100P>.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

import data
from common import OUTPUTPATH, ignore_warning
from modules.uncertainty import ChainEnsemble, decompose, losses

ignore_warning()
X, Y = data.x, data.y.replace(-1, 0).astype(int)
CASES = {
    'HPMA_CysMA': (X.core_HPMA == 1) & (X.corona_CysMA == 1),
    'MEMA_GMA': (X.core_MEMA == 1) & (X.corona_GMA == 1),
    'HPMA_GMA': ((X.core_HPMA == 1) & (X.corona_GMA == 1) & (X.dp_corona == 78) & (X.salt == 0)
                 & (X.ph == 7) & (X.charged == 0) & (X.temp == 70)),
}
STRATEGIES = ['random', 'total', 'epistemic']


def out_dir(tag):
    """tag: leaf size, with the suffix _noresample if members share the same data."""
    return os.path.join(OUTPUTPATH, f'uq_al_leaf{tag}')


def corrupt(target, seed, p):
    """Simulated lab results: (returned labels, in noisy region, wrong) for the target."""
    rng = np.random.RandomState([seed, 77])
    truth = Y.values[target]
    z = np.log(X[['conc', 'dp_core']].values[target].astype(float))
    z = (z - z.mean(0)) / z.std(0)
    dist = np.linalg.norm(z - z[rng.randint(len(target))], axis=1)
    region = np.zeros(len(target), bool)
    region[np.argsort(dist, kind='stable')[:round(len(target) / 3)]] = True
    wrong = region & (rng.rand(len(target)) < p)
    phases = np.unique(truth, axis=0)       # wrong results are other phases of this diagram
    returned = truth.copy()
    for i in np.where(wrong)[0]:
        other = phases[(phases != truth[i]).any(axis=1)]
        returned[i] = other[rng.randint(len(other))]
    return returned, region, wrong


def run_one(task):
    case, strategy, seed, leaf, members, trees, budget, resample, tag, noise = task
    t0 = time.time()
    x, y = X.values.astype(float), Y.values
    target = np.where(CASES[case])[0]
    seen = y.copy()                         # labels as the simulated lab returns them
    if noise:
        seen[target], region, wrong = corrupt(target, seed, noise)
    train, pool = list(np.where(~CASES[case])[0]), list(target)
    rng = np.random.RandomState(seed)
    rounds = min(budget or len(target) - 1, len(target) - 1)
    rows = []
    for m in range(rounds + 1):
        ens = ChainEnsemble(members, trees, leaf, seed, bootstrap=resample).fit(x[train], seen[train])
        q = ens.member_probs(x[target])
        rf = ChainEnsemble(1, 200, 1, seed, bootstrap=False).fit(x[train], seen[train])
        held = np.isin(target, pool)
        row = dict(case=case, strategy=strategy, seed=seed, round=m)
        for name, p in [('ens', q.mean(axis=0)), ('rf', rf.predict_full_proba(x[target]))]:
            err, ham, ll = losses(p, y[target])
            for k, v in [('error', err), ('hamming', ham), ('logloss', ll)]:
                row[f'{name}_full_{k}'] = v.mean()
                row[f'{name}_holdout_{k}'] = v[held].mean()
        total, alea, epi = decompose(q)
        row.update(mean_total=total[held].mean(), mean_aleatoric=alea[held].mean(),
                   mean_epistemic=epi[held].mean())
        if noise:
            for part, v in [('total', total), ('aleatoric', alea), ('epistemic', epi)]:
                row[f'noisy_{part}'] = v[held & region].mean() if (held & region).any() else np.nan
                row[f'clean_{part}'] = v[held & ~region].mean() if (held & ~region).any() else np.nan
        if m < rounds:
            if strategy == 'random':
                pick = pool[rng.randint(len(pool))]
            else:
                score = total if strategy == 'total' else epi
                pick = target[held][int(np.argmax(score[held]))]
            row['acquired'] = pick
            if noise:
                at = int(np.where(target == pick)[0][0])
                row.update(in_region=region[at], wrong=wrong[at])
            pool.remove(pick)
            train.append(pick)
        rows.append(row)
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir(tag), f'{case}__{strategy}__{seed}.csv')
    df.to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)
    return case, strategy, seed, time.time() - t0


def run(a):
    os.makedirs(out_dir(a.tag), exist_ok=True)
    tasks = [(c, s, seed, a.leaf, a.members, a.trees, a.budget, a.resample, a.tag, a.noise)
             for seed in range(1000, 1000 + a.seeds)
             for c in ['HPMA_GMA', 'MEMA_GMA', 'HPMA_CysMA'] for s in STRATEGIES]
    tasks = [t for t in tasks if not os.path.exists(
        os.path.join(out_dir(a.tag), f'{t[0]}__{t[1]}__{t[2]}.csv'))]
    print(len(tasks), 'runs to do', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        for i, f in enumerate(as_completed([pool.submit(run_one, t) for t in tasks]), 1):
            c, s, seed, dt = f.result()
            print(f'[{i}/{len(tasks)}] {c} {s} {seed} {dt:.0f}s, elapsed {(time.time()-t0)/60:.1f} min', flush=True)


def analyse(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = out_dir(a.tag)
    df = pd.concat([pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith('.csv')])
    metrics = ['ens_full_error', 'ens_holdout_error', 'ens_full_logloss', 'ens_holdout_logloss',
               'rf_full_error', 'rf_holdout_error']
    keys = ['case', 'strategy', 'seed']
    area = df.groupby(keys)[metrics].mean()
    to5 = df[df.ens_full_error <= 0.05].groupby(keys)['round'].min().rename('rounds_to_5pct')
    summ = area.join(to5).reset_index()
    summ.to_csv(os.path.join(OUTPUTPATH, f'uq_al_leaf{a.tag}_summary.csv'), index=False)
    print('seeds per cell:', summ.groupby(['case', 'strategy']).size().unique())
    print('\n=== mean over the learning curve (lower is better) ===')
    print(summ.groupby(['case', 'strategy'])[metrics].mean().round(4).to_string())
    n5 = summ.groupby(['case', 'strategy'])['rounds_to_5pct'].agg(['mean', 'count'])
    print('\nrounds to <=5% ensemble error (count = seeds that reached it)\n', n5.round(1).to_string())

    rows = []
    for metric in metrics:
        w = summ.pivot_table(index=['case', 'seed'], columns='strategy', values=metric)
        for s, b in [('total', 'random'), ('epistemic', 'random'), ('epistemic', 'total')]:
            for case in list(CASES):
                diff = (w[s] - w[b]).loc[case].dropna()
                same = np.allclose(diff, 0)
                rows.append(dict(metric=metric, comparison=f'{s} - {b}', case=case, diff=diff.mean(),
                                 wins=int((diff < 0).sum()), n=len(diff),
                                 p_t=1.0 if same else ttest_rel(w[s].loc[case], w[b].loc[case])[1],
                                 p_wilcoxon=1.0 if same else wilcoxon(diff)[1]))
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(os.path.join(OUTPUTPATH, f'uq_al_leaf{a.tag}_comparisons.csv'), index=False)
    print('\n=== paired on seed; negative diff favours the first strategy ===')
    print(cmp_.round(4).to_string(index=False))

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.4), sharey='row')
    colors = {'random': '#888888', 'total': '#0072B2', 'epistemic': '#D55E00'}
    for j, case in enumerate(CASES):
        for i, (metric, label) in enumerate([('ens_full_error', 'phase error, all target points'),
                                             ('ens_holdout_error', 'phase error, unacquired points')]):
            for s in STRATEGIES:
                g = df[(df.case == case) & (df.strategy == s)].groupby('round')[metric]
                m, se = g.mean(), g.sem()
                ax[i, j].plot(m.index, m, color=colors[s], label=s)
                ax[i, j].fill_between(m.index, m - se, m + se, color=colors[s], alpha=0.2, lw=0)
            ax[i, j].set(title=case.replace('_', ' / '), xlabel='acquired experiments', ylim=(0, None))
            if j == 0:
                ax[i, j].set_ylabel(label)
    ax[0, 0].legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.join(OUTPUTPATH, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(OUTPUTPATH, 'figures', f'uq_al_leaf{a.tag}.png'), dpi=160)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'analyse'])
    ap.add_argument('--leaf', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--members', type=int, default=50)
    ap.add_argument('--trees', type=int, default=25)
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--no-resample', dest='resample', action='store_false')
    ap.add_argument('--noise', type=float, default=0.0)
    a = ap.parse_args()
    a.tag = f'{a.leaf}' + ('' if a.trees == 25 else f'_trees{a.trees}') + ('' if a.resample else '_noresample')
    a.tag += f'_noise{round(100 * a.noise)}' if a.noise else ''
    run(a) if a.cmd == 'run' else analyse(a)
