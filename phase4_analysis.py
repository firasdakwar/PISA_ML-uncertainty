"""Phase 4 analysis: where, if anywhere, does BALD beat total entropy?

Reads output/phase4.csv and output/phase4_summary.csv and answers one question
per cell of the design: holding the model, the case and the seed fixed, does
ranking candidates by the epistemic term beat ranking them by total entropy?

Every comparison is paired on seed and on the model that produced both scores,
so a difference can only come from the decomposition.

    python phase4_analysis.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import OUTPUTPATH

METRICS = ['alc_error', 'alc_holdout_error', 'rounds_to_05', 'final_error']


def paired_table(summary, metric='alc_error'):
    """BALD minus entropy, within (case, member, leaf, noise), paired on seed."""
    rows = []
    keys = ['case', 'member', 'min_samples_leaf', 'noise']
    for key, g in summary[summary.member != 'single'].groupby(keys):
        b = g[g.score == 'bald'].set_index('seed')[metric]
        e = g[g.score == 'entropy'].set_index('seed')[metric]
        seeds = sorted(set(b.index) & set(e.index))
        if len(seeds) < 2:
            continue
        bb, ee = b.loc[seeds].astype(float), e.loc[seeds].astype(float)
        d = (bb - ee).dropna()
        if len(d) < 2 or np.allclose(d, 0):
            t, p = np.nan, 1.0
        else:
            t, p = stats.ttest_rel(bb[d.index], ee[d.index])
        rows.append(dict(zip(keys, key)) | {
            'bald': bb.mean(), 'entropy': ee.mean(),
            'diff': d.mean(), 'wins': int((d < 0).sum()), 'n': len(d), 'p': p})
    return pd.DataFrame(rows)


def paper_baseline_table(summary, metric='alc_error'):
    """Every arm against the paper's single-model entropy, same leaf and noise."""
    rows = []
    for key, g in summary.groupby(['case', 'min_samples_leaf', 'noise']):
        base = g[g.arm.str.startswith('single_entropy')].set_index('seed')[metric]
        if not len(base):
            continue
        for arm, ga in g.groupby('arm'):
            a = ga.set_index('seed')[metric]
            seeds = sorted(set(a.index) & set(base.index))
            if len(seeds) < 2:
                continue
            aa, bb = a.loc[seeds].astype(float), base.loc[seeds].astype(float)
            d = (aa - bb).dropna()
            t, p = ((np.nan, 1.0) if np.allclose(d, 0)
                    else stats.ttest_rel(aa[d.index], bb[d.index]))
            rows.append({'case': key[0], 'min_samples_leaf': key[1], 'noise': key[2],
                         'arm': arm, 'mean': aa.mean(), 'vs_paper': d.mean(),
                         'wins': int((d < 0).sum()), 'n': len(d), 'p': p})
    return pd.DataFrame(rows)


def plot_win_map(paired, out_path, metric='alc_error'):
    """Heat map of BALD - entropy over (min_samples_leaf x noise), per member."""
    members = sorted(paired.member.unique())
    cases = sorted(paired.case.unique())
    fig, axes = plt.subplots(len(members), len(cases),
                             figsize=(4.4 * len(cases), 3.6 * len(members)),
                             squeeze=False)
    vmax = float(np.nanmax(np.abs(paired['diff']))) or 1e-6
    for i, member in enumerate(members):
        for j, case in enumerate(cases):
            ax = axes[i][j]
            sub = paired[(paired.member == member) & (paired.case == case)]
            if sub.empty:
                ax.axis('off'); continue
            grid = sub.pivot(index='min_samples_leaf', columns='noise', values='diff')
            im = ax.imshow(grid.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(len(grid.columns)))
            ax.set_xticklabels([f'{c:g}' for c in grid.columns])
            ax.set_yticks(range(len(grid.index)))
            ax.set_yticklabels(grid.index)
            ax.set_xlabel('label noise')
            ax.set_ylabel('min_samples_leaf')
            ax.set_title(f'{member} members — {case}', fontsize=10)
            for a, leaf in enumerate(grid.index):
                for b, noise in enumerate(grid.columns):
                    v = grid.values[a, b]
                    if np.isfinite(v):
                        ax.text(b, a, f'{v:+.3f}', ha='center', va='center',
                                fontsize=8,
                                color='white' if abs(v) > 0.6 * vmax else 'black')
    fig.colorbar(im, ax=axes, shrink=0.6,
                 label=f'{metric}:  BALD − entropy   (blue = BALD better)')
    fig.suptitle('Does the epistemic/aleatoric split ever help?', y=1.0, fontsize=12)
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    print('saved', out_path)


def plot_curves(df, out_path):
    """Learning curves per noise level, at each leaf size, averaged over cases."""
    leaves = sorted(df.min_samples_leaf.unique())
    noises = sorted(df.noise.unique())
    style = {'random': ('#888888', 'random'),
             'single_entropy': ('#D55E00', 'single entropy (paper)'),
             'forest_entropy': ('#0072B2', 'forest entropy'),
             'forest_bald': ('#56B4E9', 'forest BALD'),
             'tree_entropy': ('#009E73', 'tree entropy'),
             'tree_bald': ('#CC79A7', 'tree BALD')}
    fig, axes = plt.subplots(len(leaves), len(noises),
                             figsize=(4.6 * len(noises), 3.6 * len(leaves)),
                             squeeze=False, sharey=True)
    for i, leaf in enumerate(leaves):
        for j, noise in enumerate(noises):
            ax = axes[i][j]
            sub = df[(df.min_samples_leaf == leaf) & (df.noise == noise)]
            for prefix, (color, label) in style.items():
                s = sub[sub.arm.str.startswith(prefix)]
                if s.empty:
                    continue
                g = s.groupby('round')['full_test_error']
                ax.plot(g.mean().index, g.mean().values, color=color, lw=1.7,
                        label=label if (i == 0 and j == 0) else None)
            ax.set_title(f'min_samples_leaf={leaf}, noise={noise:g}', fontsize=10)
            ax.grid(alpha=0.3, lw=0.5)
            if i == len(leaves) - 1:
                ax.set_xlabel('acquired experiments $m$')
            if j == 0:
                ax.set_ylabel('full-phase error')
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle('Phase 4 learning curves (mean over cases and seeds)', y=1.0, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    print('saved', out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prefix', default='phase4')
    ap.add_argument('--metric', default='alc_error', choices=METRICS)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(OUTPUTPATH, f'{args.prefix}.csv'))
    summary = pd.read_csv(os.path.join(OUTPUTPATH, f'{args.prefix}_summary.csv'))

    paired = paired_table(summary, args.metric)
    vs_paper = paper_baseline_table(summary, args.metric)
    paired.to_csv(os.path.join(OUTPUTPATH, f'{args.prefix}_bald_vs_entropy.csv'), index=False)
    vs_paper.to_csv(os.path.join(OUTPUTPATH, f'{args.prefix}_vs_paper.csv'), index=False)

    print('=== BALD vs total entropy, same model, paired on seed ===')
    print(paired.sort_values(['member', 'min_samples_leaf', 'noise', 'case'])
          .round(4).to_string(index=False))

    wins = paired[(paired['diff'] < 0) & (paired['p'] < 0.05)]
    print(f'\ncells where BALD significantly beats entropy: {len(wins)} of {len(paired)}')
    if len(wins):
        print(wins.round(4).to_string(index=False))

    print('\n=== pooled over cases ===')
    print(paired.groupby(['member', 'min_samples_leaf', 'noise'])[['bald', 'entropy', 'diff']]
          .mean().round(4).to_string())

    print('\n=== every arm vs the paper\'s single-model entropy ===')
    print(vs_paper.groupby(['min_samples_leaf', 'noise', 'arm'])[['mean', 'vs_paper']]
          .mean().round(4).to_string())

    figdir = os.path.join(OUTPUTPATH, 'figures')
    os.makedirs(figdir, exist_ok=True)
    plot_win_map(paired, os.path.join(figdir, f'{args.prefix}_win_map.png'), args.metric)
    plot_curves(df, os.path.join(figdir, f'{args.prefix}_curves.png'))


if __name__ == '__main__':
    main()
