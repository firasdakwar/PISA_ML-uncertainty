"""Does the number of trees per forest hide epistemic uncertainty?

Each ensemble member is itself a forest, and averaging trees inside a member removes
part of the disagreement between members (epistemic collapse, Kirsch, TMLR 2025).
Repeats the new-monomer check and the rejection test with 1 and 5 trees per forest;
25 trees comes from output/uq_oof.csv (uncertainty_evaluation.py fit). Leaf size 2.

    python uncertainty_trees.py fit --jobs 6
    python uncertainty_trees.py analyse
    python uncertainty_trees.py compare    # active learning runs with --trees 1, 5 and 25
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from common import OUTPUTPATH
from uncertainty_evaluation import OOF, REGIMES, folds, rejection_curve, run_fold

LEAF, MEMBERS = 2, 50
PATH = os.path.join(OUTPUTPATH, 'uq_trees_oof.csv')
PARTS = ['total', 'aleatoric', 'epistemic']


def job(task):
    return run_fold(task).assign(trees=task[4])


def fit(a):
    tasks = [(r, f, LEAF, MEMBERS, t) for t in (5, 1) for r in REGIMES for f in range(len(folds(r)))]
    with ProcessPoolExecutor(a.jobs) as pool:
        pd.concat(pool.map(job, tasks)).to_csv(PATH, index=False)


def analyse(a):
    old = pd.read_csv(OOF)
    df = pd.concat([pd.read_csv(PATH), old[old.model == f'ens_leaf{LEAF}'].assign(trees=25)])
    checks, rel = [], []
    for t, d in df.groupby('trees'):
        s = d[d.regime == 'interpolation'].set_index('point')
        n = d[d.regime == 'extrapolation'].set_index('point')
        for part in PARTS:
            pair = (n[part] - s.loc[n.index, part]).groupby(n.group).mean()
            checks.append(dict(trees=t, part=part, seen=s.loc[n.index, part].mean(), new=n[part].mean(),
                               pairs_up=int((pair > 0).sum()), n_pairs=len(pair), p=wilcoxon(pair)[1]))
        for regime, g in d.groupby('regime'):
            r = dict(trees=t, regime=regime, error=g.groupby('fold').error.mean().mean(), aurc_random=g.error.mean())
            for part in PARTS:
                r[f'aurc_{part}'] = rejection_curve(g[part], g.error).mean()
                r[f'rho_{part}'] = spearmanr(g[part], g.error)[0]
            parts, rng, bs = [h for _, h in g.groupby('group')], np.random.RandomState(0), []
            for _ in range(500):        # resample whole monomer pairs
                z = pd.concat([parts[i] for i in rng.randint(0, len(parts), len(parts))])
                bs.append(rejection_curve(z.epistemic, z.error).mean() - rejection_curve(z.total, z.error).mean())
            r['epi_minus_total_lo'], r['epi_minus_total_hi'] = np.percentile(bs, [2.5, 97.5])
            rel.append(r)
    for name, rows in [('new_pairs', checks), ('reliability', rel)]:
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(OUTPUTPATH, f'uq_trees_{name}.csv'), index=False)
        print(f'\n=== {name} ===\n' + t.round(3).to_string(index=False))


def compare(a):
    """Active learning error and pick behaviour for 1, 5 and 25 trees per forest."""
    import uncertainty_picks as up
    from uncertainty_active_learning import STRATEGIES, out_dir
    up.Case_.update({n: up.Case(n) for n in up.NAMES})
    rows, sets = [], {}
    for trees, tag in [(1, f'{LEAF}_trees1'), (5, f'{LEAF}_trees5'), (25, f'{LEAF}')]:
        for name, c in up.Case_.items():
            for s in STRATEGIES:
                for seed in range(1000, 1010):
                    d = pd.read_csv(os.path.join(out_dir(tag), f'{name}__{s}__{seed}.csv'))
                    p = up.picks(tag, name, s, seed)
                    sets[trees, name, s, seed] = set(p[:c.k])
                    near = [c.d[:, p[:m]].min(axis=1) for m in range(1, c.k)]
                    step = np.mean([v[p[m]] / np.delete(v, p[:m]).mean() for m, v in enumerate(near, 1)])
                    rows.append(dict(trees=trees, case=name, strategy=s, seed=seed, step=step,
                                     ens=d.ens_full_error.mean(), ens_holdout=d.ens_holdout_error.mean(),
                                     rf=d.rf_full_error.mean(), rf_holdout=d.rf_holdout_error.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUTPUTPATH, 'uq_trees_al_runs.csv'), index=False)
    m = ['ens', 'ens_holdout', 'rf', 'rf_holdout', 'step']
    print(t.groupby(['case', 'trees', 'strategy'])[m].mean().round(3).to_string())
    w = t.set_index(['trees', 'case', 'strategy', 'seed']).sort_index()
    out = []
    for o in m[:4]:
        for name in up.NAMES:
            e = {(k, s): w.loc[(k, name, s), o] for k in (1, 5, 25) for s in STRATEGIES}
            pairs = [(f'{k} trees: {x} - {y}', e[k, x] - e[k, y]) for k in (1, 5, 25)
                     for x, y in [('epistemic', 'total'), ('epistemic', 'random'), ('total', 'random')]]
            pairs += [(f'{x}: 1 - 25 trees', e[1, x] - e[25, x]) for x in STRATEGIES]
            for label, diff in pairs:
                p = 1.0 if np.allclose(diff, 0) else wilcoxon(diff)[1]
                out.append(dict(error=o, comparison=label, case=name, diff=diff.mean(),
                                seeds_lower=int((diff < 0).sum()), p=p))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(OUTPUTPATH, 'uq_trees_al_comparisons.csv'), index=False)
    for v in ['diff', 'p', 'seeds_lower']:
        print('\n' + v + '\n' + out.pivot_table(index=['error', 'comparison'], columns='case', values=v).round(3).to_string())
    print('\nshare of first-third picks common to total and epistemic')
    for name, c in up.Case_.items():
        print(name, {k: round(np.mean([len(sets[k, name, 'total', i] & sets[k, name, 'epistemic', i]) / c.k
                                       for i in range(1000, 1010)]), 2) for k in (1, 5, 25)}, 'chance', round(c.k / c.n, 2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'analyse', 'compare'])
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    {'fit': fit, 'analyse': analyse, 'compare': compare}[a.cmd](a)
