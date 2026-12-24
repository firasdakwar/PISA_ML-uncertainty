"""
Phase 1 of the active learning study: does *choosing* points help, or only adding them?

Lu et al. (2023, Figure 8) report active learning trajectories for three monomer
pairs but never compare against a control, so the reported error reductions cannot
be attributed to the acquisition function. This script re-runs the same three case
studies under both max-entropy acquisition and random acquisition, repeated over
seeds, so the two can be compared with error bars.

Evaluation uses the *full* initial test set (`full_test_*`) at every round. The
`test_*` columns are measured on the shrinking pool of not-yet-acquired points and
are therefore not comparable across rounds.

Run from the repository root:

    .venv\\Scripts\\python active_learning_evaluation.py [--seeds N] [--cases ...] [--quick]
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import data
from common import OUTPUTPATH, ignore_warning
from modules.experiments import ActiveLearningExperiment, error, hamming_loss
from modules.multilabel import ProbabilisticClassifierChain

ignore_warning()

# The three case studies of Figure 8, as selected in the paper: the only monomer
# pairs whose largest shared condition had >= 20 points, varying concentration and
# core degree of polymerisation, with all three morphologies present.
#
# For HPMA/CysMA and MEMA/GMA every point of the monomer pair shares one condition,
# so holding out the pair *is* holding out the condition (full extrapolation). GMA
# with HPMA is the dominant combination in the data set, so there the target
# condition must be stated explicitly: without it, HPMA/GMA points remain in the
# training set and the scenario is no longer extrapolation.
CASES = {
    'HPMA_CysMA': lambda x: (x['core_HPMA'] == 1) & (x['corona_CysMA'] == 1),
    'MEMA_GMA':   lambda x: (x['core_MEMA'] == 1) & (x['corona_GMA'] == 1),
    'HPMA_GMA':   lambda x: ((x['core_HPMA'] == 1) & (x['corona_GMA'] == 1)
                             & (x['dp_corona'] == 78) & (x['salt'] == 0) & (x['ph'] == 7)
                             & (x['charged'] == 0) & (x['temp'] == 70)),
}

STRATEGIES = ['max_entropy', 'random']
ALL_STRATEGIES = ['max_entropy', 'random', 'bald', 'max_aleatoric', 'ensemble_entropy']


def make_estimator(seed, n_jobs=1):
    """Random forest classifier chain with a per-repeat seed.

    models.random_forest_pcc fixes random_state=1000; max-entropy acquisition is
    deterministic given the fit, so varying this seed is what produces spread for
    the active learning arm.
    """
    base = RandomForestClassifier(random_state=seed, min_samples_leaf=1, n_estimators=200,
                                  n_jobs=n_jobs)
    return ProbabilisticClassifierChain(base)


def run_case(name, query, strategy, seed, budget=None, verbose=0,
             n_ensemble=1, n_jobs=1):
    x = data.x
    y = data.y.filter(['sphere', 'worm', 'vesicle', 'other'], axis=1).replace(-1, 0)
    mask = query(x)
    k = budget if budget is not None else int(mask.sum()) - 1
    # Ensemble members are seeded off the run's seed so they differ from the
    # evaluated model (member 0) but stay reproducible.
    exp = ActiveLearningExperiment(
        make_estimator(seed, n_jobs),
        x[~mask], x[mask], y[~mask], y[mask], k,
        evaluators=[hamming_loss, error],
        verbose=verbose, strategy=strategy, random_state=seed, evaluate_train=False,
        n_ensemble=n_ensemble,
        ensemble_factory=lambda m: make_estimator(seed + 10000 * m, n_jobs),
    ).run()
    res = exp.results_.copy()
    res.insert(0, 'case', name)
    res.insert(1, 'strategy', strategy)
    res.insert(2, 'seed', seed)
    res['n_target'] = int(mask.sum())
    return res


def summarise(df):
    """Per (case, strategy, seed): area under the full-phase error curve, and the
    number of acquisitions needed to reach <= 5% and 0% error."""
    rows = []
    for (case, strategy, seed), g in df.groupby(['case', 'strategy', 'seed']):
        g = g.sort_values('round')
        err = g['full_test_error'].to_numpy()
        reached = {}
        for thr in (0.05, 0.0):
            hit = np.where(err <= thr)[0]
            reached[thr] = int(g['round'].to_numpy()[hit[0]]) if len(hit) else np.nan
        rows.append({
            'case': case, 'strategy': strategy, 'seed': seed,
            'alc_error': float(err.mean()),          # area under learning curve (normalised)
            'error_at_0': float(err[0]),
            'final_error': float(err[-1]),
            'rounds_to_05': reached[0.05],
            'rounds_to_0': reached[0.0],
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10, help='repeats per strategy')
    ap.add_argument('--cases', nargs='*', default=list(CASES), choices=list(CASES))
    ap.add_argument('--budget', type=int, default=None, help='override acquisitions per run')
    ap.add_argument('--quick', action='store_true', help='smoke test: 1 seed, budget 3')
    ap.add_argument('--out', default='active_learning')
    ap.add_argument('--strategies', nargs='*', default=STRATEGIES, choices=ALL_STRATEGIES)
    ap.add_argument('--n-ensemble', type=int, default=4,
                    help='ensemble members for bald/max_aleatoric (member 0 is the evaluated model)')
    ap.add_argument('--n-jobs', type=int, default=1, help='threads per random forest fit')
    args = ap.parse_args()

    seeds = range(1000, 1000 + (1 if args.quick else args.seeds))
    budget = 3 if args.quick else args.budget

    frames = []
    for case in args.cases:
        for strategy in args.strategies:
            for seed in seeds:
                t = time.time()
                frames.append(run_case(case, CASES[case], strategy, seed, budget,
                                       n_ensemble=args.n_ensemble, n_jobs=args.n_jobs))
                print(f'{case:12s} {strategy:12s} seed={seed}  {time.time()-t:6.1f}s', flush=True)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(OUTPUTPATH, f'{args.out}.csv'), index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(OUTPUTPATH, f'{args.out}_summary.csv'), index=False)

    print()
    print(summary.groupby(['case', 'strategy'])[
        ['alc_error', 'final_error', 'rounds_to_05']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
