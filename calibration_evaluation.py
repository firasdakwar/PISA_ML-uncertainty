"""Phase 2: how trustworthy are the probabilities that drive acquisition?

Lu et al. (2023) acquire the experiment whose predicted joint phase distribution
has the highest entropy (eq. 16). That is only a sensible thing to do if the
predicted probabilities mean what they say. The paper reports log loss, which
confounds calibration with sharpness, and never measures calibration directly.

This script reuses the fitted models from the two baseline experiments -- no
refitting -- and reports, per model and per CV regime:

  * joint (full-phase) calibration: is a prediction made with confidence p
    correct about p of the time?
  * marginal (per-morphology) calibration: the same question per label.
  * uncertainty-error correspondence: do points the model calls uncertain
    actually get predicted wrongly more often? This is the assumption the
    acquisition function rests on, and it is weaker than calibration.

Run from the repo root:

    python calibration_evaluation.py

Reads baseline_results/{interpolation,extrapolation}.pkl (fall back to output/),
writes output/calibration_*.csv and output/figures/calibration_*.png.
"""

import os
import pickle
import argparse

import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.model_selection import KFold

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import ignore_warning, OUTPUTPATH
import data
from modules.experiments import GroupKFoldSpecial

ignore_warning()

SEED = 1000
RESULT_DIRS = ['baseline_results', OUTPUTPATH]
N_BINS = 10


def load_experiment(name):
    for d in RESULT_DIRS:
        p = os.path.join(d, f'{name}.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as f:
                return pickle.load(f), p
    raise FileNotFoundError(
        f'{name}.pkl not found in {RESULT_DIRS}. Run model_evaluation_{name}.py first.')


def splits_for(name, x, y, groups):
    """Regenerate the fold sequence used by the baseline scripts.

    Both splitters are deterministic, so split i here is the split that produced
    fitted_[model][i] in the pickle.
    """
    if name == 'interpolation':
        return list(KFold(30, shuffle=True, random_state=SEED).split(x, y, groups))
    return list(GroupKFoldSpecial(len(set(data.comp_ids)), size=22).split(x, y, groups))


def out_of_fold_predictions(experiment, name, x, y, groups):
    """Concatenate held-out predictions over all folds, for every fitted model."""
    folds = splits_for(name, x, y, groups)
    out = {}
    for model, fits in experiment.fitted_.items():
        if len(fits) != len(folds):
            raise RuntimeError(
                f'{name}/{model}: {len(fits)} fitted models but {len(folds)} folds; '
                'the splitter no longer matches the pickle.')
        marg, joint, truth = [], [], []
        for (_, test_idx), est in zip(folds, fits):
            x_test, y_test = x.iloc[test_idx], y.iloc[test_idx]
            marg.append(est.predict_proba(x_test))
            joint.append(est.predict_full_proba(x_test))
            truth.append(y_test.values)
        patterns = np.array(fits[0].patterns_)
        out[model] = dict(marginal=np.vstack(marg),
                          joint=np.vstack(joint),
                          y=np.vstack(truth),
                          patterns=patterns)
    return out


def binned(conf, correct, n_bins=N_BINS):
    """Equal-width reliability bins. Returns per-bin (conf, acc, count)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            rows.append((np.nan, np.nan, 0))
        else:
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return np.array([r[:2] for r in rows]), np.array([r[2] for r in rows])


def ece_mce(conf, correct, n_bins=N_BINS):
    stats, counts = binned(conf, correct, n_bins)
    ok = counts > 0
    gaps = np.abs(stats[ok, 0] - stats[ok, 1])
    w = counts[ok] / counts.sum()
    return float((gaps * w).sum()), float(gaps.max()) if ok.any() else np.nan


def joint_scores(pred):
    """Confidence and correctness of the argmax full-phase prediction."""
    joint, y, patterns = pred['joint'], pred['y'], pred['patterns']
    k = joint.argmax(axis=1)
    conf = joint[np.arange(len(joint)), k]
    correct = (patterns[k] == y).all(axis=1).astype(float)
    return conf, correct


def marginal_scores(pred):
    """Pooled per-label probabilities and outcomes."""
    return pred['marginal'].ravel(), pred['y'].ravel().astype(float)


def uncertainty_error_correspondence(pred, n_bins=5):
    """Error rate as a function of predicted joint entropy (the acquisition score).

    Calibration asks whether p is numerically right. Acquisition only needs the
    weaker property that ranking by entropy ranks by error. Both are reported
    because a model can fail the first and still pass the second.
    """
    joint, _ = pred['joint'], pred['y']
    _, correct = joint_scores(pred)
    h = entropy(joint, axis=1)
    order = np.argsort(h)
    chunks = np.array_split(order, n_bins)
    rows = []
    for i, c in enumerate(chunks):
        rows.append(dict(quintile=i + 1,
                         mean_entropy=float(h[c].mean()),
                         error_rate=float(1 - correct[c].mean()),
                         n=len(c)))
    # Spearman between entropy and error, computed on the raw points.
    from scipy.stats import spearmanr
    rho, p = spearmanr(h, 1 - correct)
    return pd.DataFrame(rows), float(rho), float(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--regimes', nargs='+', default=['interpolation', 'extrapolation'])
    ap.add_argument('--bins', type=int, default=N_BINS)
    args = ap.parse_args()

    x = data.x1
    y = data.y.replace(-1.0, 0.0)
    groups = data.comp_ids.array

    summary, rel_rows, unc_rows = [], [], []
    preds = {}

    for regime in args.regimes:
        exp, path = load_experiment(regime)
        print(f'[{regime}] loaded {path}', flush=True)
        preds[regime] = out_of_fold_predictions(exp, regime, x, y, groups)
        del exp

        for model, pred in preds[regime].items():
            jc, jk = joint_scores(pred)
            mc, mk = marginal_scores(pred)
            j_ece, j_mce = ece_mce(jc, jk, args.bins)
            m_ece, m_mce = ece_mce(mc, mk, args.bins)
            quint, rho, rho_p = uncertainty_error_correspondence(pred)

            summary.append(dict(
                regime=regime, model=model,
                joint_ece=j_ece, joint_mce=j_mce,
                joint_mean_conf=float(jc.mean()), joint_accuracy=float(jk.mean()),
                joint_overconfidence=float(jc.mean() - jk.mean()),
                marginal_ece=m_ece, marginal_mce=m_mce,
                marginal_brier=float(np.mean((mc - mk) ** 2)),
                entropy_error_spearman=rho, entropy_error_p=rho_p,
                n=len(jc)))

            for kind, (c, k) in [('joint', (jc, jk)), ('marginal', (mc, mk))]:
                stats, counts = binned(c, k, args.bins)
                for b in range(args.bins):
                    rel_rows.append(dict(regime=regime, model=model, kind=kind, bin=b,
                                         confidence=stats[b, 0], accuracy=stats[b, 1],
                                         count=int(counts[b])))

            q = quint.assign(regime=regime, model=model)
            unc_rows.append(q)
            print(f'  {model:14s} joint ECE={j_ece:.3f}  marginal ECE={m_ece:.3f}  '
                  f'overconfidence={jc.mean() - jk.mean():+.3f}  rho(H,err)={rho:.3f}', flush=True)

    os.makedirs(os.path.join(OUTPUTPATH, 'figures'), exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUTPATH, 'calibration_summary.csv'), index=False)
    pd.DataFrame(rel_rows).to_csv(os.path.join(OUTPUTPATH, 'calibration_reliability.csv'), index=False)
    pd.concat(unc_rows, ignore_index=True).to_csv(
        os.path.join(OUTPUTPATH, 'calibration_uncertainty_error.csv'), index=False)

    plot_reliability(pd.DataFrame(rel_rows), args.regimes)
    plot_uncertainty_error(pd.concat(unc_rows, ignore_index=True), args.regimes)
    print('\nwrote calibration_summary.csv, calibration_reliability.csv, '
          'calibration_uncertainty_error.csv and figures/')


COLORS = {'lr': '#0072B2', 'gam': '#009E73', 'rulefit': '#D55E00', 'rf': '#CC79A7'}


def _color(model):
    return COLORS.get(model.strip().lower(), '#555555')


def plot_reliability(rel, regimes):
    kinds = ['joint', 'marginal']
    fig, axes = plt.subplots(len(kinds), len(regimes),
                             figsize=(5.2 * len(regimes), 4.6 * len(kinds)),
                             squeeze=False)
    for i, kind in enumerate(kinds):
        for j, regime in enumerate(regimes):
            ax = axes[i][j]
            ax.plot([0, 1], [0, 1], ls='--', c='k', lw=1, label='perfect calibration')
            sub = rel[(rel.kind == kind) & (rel.regime == regime)]
            for model, g in sub.groupby('model'):
                g = g[g['count'] > 0]
                ax.plot(g.confidence, g.accuracy, 'o-', ms=4, lw=1.6,
                        color=_color(model), label=model)
            ax.set_title(f'{kind} — {regime}', fontsize=11)
            ax.set_xlabel('predicted probability')
            ax.set_ylabel('observed frequency')
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, lw=0.5)
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle('Reliability of PISA phase probabilities (out-of-fold)', y=1.0, fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUTPUTPATH, 'figures', 'calibration_reliability.png')
    fig.savefig(p, dpi=160, bbox_inches='tight')
    print('saved', p)


def plot_uncertainty_error(unc, regimes):
    fig, axes = plt.subplots(1, len(regimes), figsize=(5.6 * len(regimes), 4.4),
                             squeeze=False, sharey=True)
    for j, regime in enumerate(regimes):
        ax = axes[0][j]
        sub = unc[unc.regime == regime]
        for model, g in sub.groupby('model'):
            ax.plot(g.quintile, g.error_rate, 'o-', color=_color(model), label=model, lw=1.8, ms=5)
        ax.set_title(f'{regime}', fontsize=11)
        ax.set_xlabel('predicted-entropy quintile (low → high)')
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(alpha=0.3, lw=0.5)
    axes[0][0].set_ylabel('full-phase error rate')
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle('Does predicted uncertainty track actual error?', y=1.02, fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUTPUTPATH, 'figures', 'calibration_uncertainty_error.png')
    fig.savefig(p, dpi=160, bbox_inches='tight')
    print('saved', p)


if __name__ == '__main__':
    main()
