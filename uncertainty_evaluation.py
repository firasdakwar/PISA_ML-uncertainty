"""Uncertainty split and reliability of the bootstrap chain ensemble (out-of-fold).

Uses the paper's two CV regimes (30 random folds; 29 held-out monomer pairs) and
saves every out-of-fold prediction, so analysis needs no refitting.

    python uncertainty_evaluation.py fit --jobs 6     # slow, writes output/uq_oof.csv
    python uncertainty_evaluation.py analyse          # seconds
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

import data
from common import OUTPUTPATH, ignore_warning
from modules.experiments import GroupKFoldSpecial
from modules.uncertainty import ChainEnsemble, decompose, entropy_bits, losses

ignore_warning()
OOF = os.path.join(OUTPUTPATH, 'uq_oof.csv')
FIGS = os.path.join(OUTPUTPATH, 'figures')
X, Y = data.x1, data.y.replace(-1, 0).astype(int)
GROUPS = np.asarray(data.comp_ids)
REGIMES = ['interpolation', 'extrapolation']


def folds(regime):
    if regime == 'interpolation':
        return list(KFold(30, shuffle=True, random_state=1000).split(X))
    return list(GroupKFoldSpecial(len(set(GROUPS)), size=22).split(X, Y, GROUPS))


def run_fold(task):
    regime, f, leaf, n_members, n_trees = task
    train, test = folds(regime)[f]
    if leaf == 0:       # the paper's random forest chain: one model, no split
        ens = ChainEnsemble(1, 200, 1, 1000, bootstrap=False)
    else:
        ens = ChainEnsemble(n_members, n_trees, leaf, 1000)
    q = ens.fit(X.values[train], Y.values[train]).member_probs(X.values[test])
    p = q.mean(axis=0)
    total, alea, epi = decompose(q)
    err, ham, ll = losses(p, Y.values[test])
    return pd.DataFrame(dict(
        regime=regime, fold=f, model='paper_RF' if leaf == 0 else f'ens_leaf{leaf}',
        point=test, group=GROUPS[test], conf=p.max(axis=1), error=err, hamming=ham,
        logloss=ll, total=total, aleatoric=alea if leaf else np.nan,
        epistemic=epi if leaf else np.nan))


def fit(args):
    tasks = [(r, f, leaf, args.members, args.trees) for r in REGIMES
             for f in range(len(folds(r))) for leaf in [0] + args.leaves]
    frames = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, fut in enumerate(as_completed([pool.submit(run_fold, t) for t in tasks]), 1):
            frames.append(fut.result())
            if i % 30 == 0:
                print(f'{i}/{len(tasks)}', flush=True)
    pd.concat(frames).sort_values(['regime', 'model', 'fold', 'point']).to_csv(OOF, index=False)


def ece(conf, correct, bins=10):
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[b == k].mean() - correct[b == k].mean()) * (b == k).mean()
               for k in np.unique(b))


def rejection_curve(score, err):
    """Error among retained points when the most uncertain are rejected first."""
    e = np.asarray(err)[np.argsort(np.asarray(score), kind='stable')]
    return np.cumsum(e) / np.arange(1, len(e) + 1)


def boundary_fraction(k=3):
    """Share of each point's k nearest neighbours, within the same monomers and
    conditions, that have a different phase. Computed from labels only."""
    cond = [GROUPS] + [X[c].values for c in ['dp_corona', 'ph', 'salt', 'charged', 'temp']]
    key = pd.Series(list(zip(*cond)))
    phase = Y.values @ (2 ** np.arange(Y.shape[1]))
    out = np.full(len(X), np.nan)
    for _, idx in key.groupby(key).groups.items():
        idx = np.asarray(idx)
        if len(idx) < 8:
            continue
        z = np.column_stack([np.log(X['conc'].values[idx]), np.log(X['dp_core'].values[idx])])
        z = (z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1)
        d = np.linalg.norm(z[:, None] - z[None], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1, kind='stable')[:, :k]
        out[idx] = (phase[idx][nn] != phase[idx][:, None]).mean(axis=1)
    return out


def analyse(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    df = pd.read_csv(OOF)
    models = sorted(df.model.unique(), key=lambda m: (m == 'paper_RF', len(m), m))
    rng = np.random.RandomState(0)

    rows = []
    for (regime, model), g in df.groupby(['regime', 'model']):
        fm = g.groupby('fold')[['hamming', 'error', 'logloss']].mean().mean()
        r = dict(regime=regime, model=model, **fm.round(4), ece=ece(g.conf.values, 1 - g.error.values),
                 overconf=g.conf.mean() - 1 + g.error.mean())
        for s in ['total', 'aleatoric', 'epistemic']:
            if g[s].notna().all():
                r[f'aurc_{s}'] = rejection_curve(g[s], g.error).mean()
                r[f'rho_{s}'] = spearmanr(g[s], g.error)[0]
        r['aurc_random'] = g.error.mean()
        rows.append(r)
    perf = pd.DataFrame(rows)
    perf.to_csv(os.path.join(OUTPUTPATH, 'uq_reliability.csv'), index=False)
    print('=== performance (fold means), calibration, rejection (AURC, lower=better) ===')
    print(perf.round(3).to_string(index=False))

    # Check 1: the same points, predicted with vs without their monomer pair in training.
    print('\n=== check 1: same points, pair held out vs pair seen ===')
    rows = []
    for model in [m for m in models if m != 'paper_RF']:
        d = df[df.model == model]
        a = d[d.regime == 'interpolation'].set_index('point')
        b = d[d.regime == 'extrapolation'].set_index('point')
        for s in ['total', 'aleatoric', 'epistemic']:
            seen, new = a.loc[b.index, s], b[s]
            pair = (new - seen).groupby(b.group).mean()       # pairs are the unit
            rows.append(dict(model=model, part=s, seen=seen.mean(), new=new.mean(),
                             ratio=new.mean() / seen.mean(), pairs_up=int((pair > 0).sum()),
                             n_pairs=len(pair), p=wilcoxon(pair)[1]))
    c1 = pd.DataFrame(rows)
    c1.to_csv(os.path.join(OUTPUTPATH, 'uq_check_new_pairs.csv'), index=False)
    print(c1.round(4).to_string(index=False))

    # Check 2: boundary proximity from labels, interpolation predictions.
    print('\n=== check 2: near phase boundaries (interpolation) ===')
    bf = boundary_fraction()
    rows = []
    for model in [m for m in models if m != 'paper_RF']:
        d = df[(df.model == model) & (df.regime == 'interpolation')].set_index('point').sort_index()
        b = bf[d.index]
        ok = ~np.isnan(b)
        for s in ['total', 'aleatoric', 'epistemic']:
            v = d[s].values
            rows.append(dict(model=model, part=s, n=ok.sum(), interior=v[ok & (b == 0)].mean(),
                             mixed=v[ok & (b > 0) & (b < 1)].mean(), boundary=v[ok & (b == 1)].mean(),
                             rho=spearmanr(b[ok], v[ok])[0]))
    c2 = pd.DataFrame(rows)
    c2.to_csv(os.path.join(OUTPUTPATH, 'uq_check_boundary.csv'), index=False)
    print(c2.round(4).to_string(index=False))

    # Is epistemic or total the better rejection score? Resample whole monomer pairs.
    print('\n=== AURC difference vs total, 95% CI from resampling monomer pairs ===')
    for regime in REGIMES:
        for model in [m for m in models if m != 'paper_RF']:
            d = df[(df.model == model) & (df.regime == regime)]
            parts = [g for _, g in d.groupby('group')]
            for s in ['aleatoric', 'epistemic']:
                bs = []
                for _ in range(500):
                    z = [parts[i] for i in rng.randint(0, len(parts), len(parts))]
                    e = np.concatenate([g.error.values for g in z])
                    f = lambda c: rejection_curve(np.concatenate([g[c].values for g in z]), e).mean()
                    bs.append(f(s) - f('total'))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                print(f'{regime:14s}{model:11s}{s:10s} [{lo:+.3f}, {hi:+.3f}]')

    fig, ax = plt.subplots(2, 2, figsize=(10, 8.4))
    names = {'paper_RF': 'single random forest chain'}
    show = [m for m in ['ens_leaf1', f'ens_leaf{args.leaf}', 'paper_RF'] if m in models]
    for j, regime in enumerate(REGIMES):
        for m, c in zip(show, ['#0072B2', '#D55E00', '#555555']):
            g = df[(df.regime == regime) & (df.model == m)]
            b = np.minimum((g.conf * 10).astype(int), 9)
            t = g.assign(b=b, ok=1 - g.error).groupby('b').agg(conf=('conf', 'mean'), ok=('ok', 'mean'), n=('ok', 'size'))
            t = t[t.n >= 5]
            ax[0, j].plot(t.conf, t.ok, 'o-', color=c,
                          label=names.get(m, f"ensemble, leaf size {m.replace('ens_leaf', '')}"))
        ax[0, j].plot([0, 1], [0, 1], 'k--', lw=1)
        ax[0, j].set(title=f'Calibration, {regime}', xlabel='confidence in predicted phase',
                     ylabel='observed accuracy', xlim=(0, 1), ylim=(0, 1))
        g = df[(df.regime == regime) & (df.model == f'ens_leaf{args.leaf}')]
        for s, c in [('total', '#0072B2'), ('aleatoric', '#009E73'), ('epistemic', '#D55E00')]:
            cv = rejection_curve(g[s], g.error)
            rej = 1 - np.arange(1, len(cv) + 1) / len(cv)
            keep = rej <= 0.9
            ax[1, j].plot(100 * rej[keep], cv[keep], color=c, label=s)
        ax[1, j].axhline(g.error.mean(), color='#888888', ls=':', label='random rejection')
        ax[1, j].set(title=f'Rejection, {regime}',
                     xlabel='% most uncertain rejected', ylabel='phase error of the rest', ylim=(0, None))
    ax[0, 0].legend(frameon=False); ax[1, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f'uq_reliability_leaf{args.leaf}.png'), dpi=200)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'analyse'])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--members', type=int, default=50)
    ap.add_argument('--trees', type=int, default=25)
    ap.add_argument('--leaves', type=int, nargs='+', default=[1, 2, 3, 5, 10])
    ap.add_argument('--leaf', type=int, default=5, help='leaf size shown in the figure')
    a = ap.parse_args()
    fit(a) if a.cmd == 'fit' else analyse(a)
