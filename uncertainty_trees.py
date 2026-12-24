"""Does the number of trees per forest hide epistemic uncertainty?

Each ensemble member is itself a forest, and averaging trees inside a member removes
part of the disagreement between members (epistemic collapse, Kirsch, TMLR 2025).
Repeats the new-monomer check and the rejection test with 1 and 5 trees per forest;
25 trees comes from output/uq_oof.csv (uncertainty_evaluation.py fit). Leaf size 2.

    python uncertainty_trees.py fit --jobs 6
    python uncertainty_trees.py analyse
    python uncertainty_trees.py compare    # active learning runs with --trees 1, 5 and 25
    python uncertainty_trees.py stress     # move monomer descriptors away from training
    python uncertainty_trees.py figure     # central figure, after all of the above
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


def stress_fold(task):
    """The descriptor-scaling test of uncertainty_mechanism.py, for any forest size."""
    from modules.uncertainty import ChainEnsemble, decompose
    from uncertainty_evaluation import X, Y
    from uncertainty_mechanism import MCOL, SCALES
    f, trees = task
    train, test = folds('extrapolation')[f]
    x, y = X.values.astype(float), Y.values
    mu = x[train].mean(0)[MCOL]
    ens = ChainEnsemble(MEMBERS, trees, LEAF, 1000).fit(x[train], y[train])
    rows = []
    for s in SCALES:
        xs = x[test].copy()
        xs[:, MCOL] = mu + s * (xs[:, MCOL] - mu)
        rows.append(dict(trees=trees, fold=f, scale=s, **{k: v.mean() for k, v in zip(PARTS, decompose(ens.member_probs(xs)))}))
    return pd.DataFrame(rows)


def stress(a):
    n = len(folds('extrapolation'))
    with ProcessPoolExecutor(a.jobs) as pool:
        t = pd.concat(pool.map(stress_fold, [(f, k) for k in (25, 5, 1) for f in range(n)]))
    t.to_csv(os.path.join(OUTPUTPATH, 'uq_trees_stress.csv'), index=False)
    old = pd.read_csv(os.path.join(OUTPUTPATH, 'uq_mech_stress.csv'))
    old = old[old.model == 'trees'].sort_values(['fold', 'scale'])
    new = t[t.trees == 25].sort_values(['fold', 'scale'])
    print('max difference from uncertainty_mechanism.py at 25 trees:', np.abs(old[PARTS].values - new[PARTS].values).max())
    print(t.groupby(['trees', 'scale'])[PARTS].mean().round(3).to_string())
    for k, g in t.groupby('trees'):
        w = g.pivot(index='fold', columns='scale', values='epistemic')
        for s in (2, 5, 20):
            d = w[s] - w[1]
            print(f'{k} trees, epistemic x{s} vs x1: {d.mean():+.3f}, up in {(d > 0).sum()}/{len(d)}, p={wilcoxon(d)[1]:.4f}')


def figure(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from uncertainty_evaluation import FIGS
    ink, muted, grid = '#222222', '#666666', '#E4E4E4'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#999999', 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': grid,
                         'axes.axisbelow': True, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': muted, 'axes.titlelocation': 'left', 'axes.titlesize': 10.5})
    ks = [1, 5, 25]
    old = pd.read_csv(OOF)
    df = pd.concat([pd.read_csv(PATH), old[old.model == f'ens_leaf{LEAF}'].assign(trees=25)])
    st = pd.read_csv(os.path.join(OUTPUTPATH, 'uq_trees_stress.csv'))
    al = pd.read_csv(os.path.join(OUTPUTPATH, 'uq_trees_al_runs.csv'))
    rng = np.random.RandomState(0)
    size = dict(zip(ks, ['#0D366B', '#2A78D6', '#86B6EF']))      # one hue, ordered
    look = {'random': ('#777777', 's'), 'total': ('#0072B2', 'o'), 'epistemic': ('#D55E00', '^')}

    fig = plt.figure(figsize=(11.5, 8))
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=1.0)
    ax = fig.add_subplot(gs[0, :3])
    for i, k in enumerate(ks):
        d = df[df.trees == k]
        n = d[d.regime == 'extrapolation'].set_index('point')
        s = d[d.regime == 'interpolation'].set_index('point').loc[n.index]
        sums = pd.DataFrame(dict(new=n.epistemic, seen=s.epistemic)).groupby(n.group).sum().values
        change = 100 * (sums[:, 0].sum() / sums[:, 1].sum() - 1)
        bs = np.array([sums[rng.randint(0, len(sums), len(sums))].sum(0) for _ in range(5000)])
        lo, hi = np.percentile(100 * (bs[:, 0] / bs[:, 1] - 1), [2.5, 97.5])
        print(f'{k} trees: epistemic change for held-out pairs {change:+.0f}% [{lo:+.0f}, {hi:+.0f}]')
        ax.errorbar(i, change, [[change - lo], [hi - change]], fmt='o', color=size[k], ms=9, lw=2, capsize=0)
        ax.annotate(f'{change:+.0f}%', (i, change), xytext=(10, 0), textcoords='offset points', va='center')
    ax.axhline(0, color=muted, lw=1)
    ax.set(xticks=range(3), xlim=(-0.5, 2.6), xlabel='trees per forest', ylabel='change in epistemic (%)',
           title='a  Response to held-out monomer pairs')
    ax.set_xticklabels(ks)

    ax = fig.add_subplot(gs[0, 3:])
    for k in ks:
        m = st[st.trees == k].groupby('scale').epistemic.mean()
        ax.plot(m.index, m / m.iloc[0], 'o-', color=size[k], lw=2, ms=6)
        ax.annotate(f"{k} tree{'s' if k > 1 else ''}", (m.index[-1], (m / m.iloc[0]).iloc[-1]), xytext=(8, 0),
                    textcoords='offset points', va='center', bbox=dict(fc='white', ec='none', pad=1))
    ax.axhline(1, color=muted, lw=1)
    ax.set(xscale='log', xticks=[1, 2, 5, 10, 20], xlim=(0.93, 40), xlabel='monomer descriptors scaled away from training mean by',
           ylabel='epistemic relative to 1x', title='b  Artificial stress test')
    ax.set_xticklabels(['1x', '2x', '5x', '10x', '20x']); ax.minorticks_off()

    first = None
    for j, name in enumerate(['HPMA_CysMA', 'MEMA_GMA', 'HPMA_GMA']):
        ax = first = fig.add_subplot(gs[1, 2 * j:2 * j + 2], sharey=first)
        for o, s in enumerate(look):
            g = al[(al.case == name) & (al.strategy == s)].groupby('trees').ens
            m, half = g.mean().loc[ks], 2.262 * g.sem().loc[ks]      # t, 9 df
            ax.errorbar(np.arange(3) + (o - 1) * 0.07, m, half, fmt=look[s][1] + '-', color=look[s][0], lw=2, ms=7,
                        elinewidth=1.2, label=s)
        ax.set(xticks=range(3), yticks=[0.2, 0.25, 0.3, 0.35, 0.4], xlabel='trees per forest', title=f"{'cde'[j]}  Selection, {name.replace('_', ' / ')}")
        ax.set_xticklabels(ks)
        if j == 0:
            ax.set_ylabel('mean phase error (lower is better)')
            handles = ax.get_legend_handles_labels()
    fig.legend(*handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'uq_trees_central.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'analyse', 'compare', 'stress', 'figure'])
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    {'fit': fit, 'analyse': analyse, 'compare': compare, 'stress': stress, 'figure': figure}[a.cmd](a)
