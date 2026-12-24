"""Phase 4: does the epistemic/aleatoric split ever beat total entropy?

Phase 3 found BALD losing to the paper's max-entropy acquisition. That test used
one ensemble construction (4 bootstrap forests) at one tree depth (the paper's
min_samples_leaf=1) on clean labels, so the negative result had three obvious
escape routes. This phase closes them.

  * member type -- `forest` members are bootstrap-resampled forests, as in
    Phase 3; `tree` members are the individual trees of the fitted forest, which
    cost nothing extra and give a 200-member ensemble instead of 4.
  * min_samples_leaf -- at the paper's value of 1 every leaf is pure, so each
    tree's own distribution is degenerate and the aleatoric term is identically
    zero; tree-level BALD is then *the same function* as tree-level entropy.
    Larger leaves move mass into the aleatoric term and are what make the split
    meaningful at all.
  * label noise -- theory says BALD should win when outcomes are unreliable,
    because entropy chases irreducible ambiguity while BALD ignores it. Noise is
    applied only to the label recorded when a point is acquired; evaluation
    always uses the clean ground truth, so the arms stay comparable across
    noise levels.

Every BALD arm is paired against total entropy computed from the same model, so
a difference can only come from the decomposition.

Arms (per min_samples_leaf L and noise level):

    random                 control: uniform choice from the pool
    single_entropy_lL      the paper's strategy: H of one model's joint
    forest_entropy_lL      H of the mean of the bootstrap-forest ensemble
    forest_bald_lL         mutual information over the same ensemble
    tree_entropy_lL        H of the mean over the forest's own trees
    tree_bald_lL           mutual information over the same trees

At L=1 and zero noise, `single_entropy_l1`, `random` and `forest_bald_l1`
reproduce the committed Phase 1 and Phase 3 curves exactly.

Run from the repo root:

    python phase4_evaluation.py --seeds 10 --jobs 4
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import entropy

import data
from common import OUTPUTPATH, ignore_warning
from modules.experiments import ActiveLearningExperiment, error, hamming_loss
from modules.fast_forest import make_fast_chain

ignore_warning()

TARGETS = ['sphere', 'worm', 'vesicle', 'other']

CASES = {
    'HPMA_CysMA': lambda x: (x['core_HPMA'] == 1) & (x['corona_CysMA'] == 1),
    'MEMA_GMA':   lambda x: (x['core_MEMA'] == 1) & (x['corona_GMA'] == 1),
    'HPMA_GMA':   lambda x: ((x['core_HPMA'] == 1) & (x['corona_GMA'] == 1)
                             & (x['dp_corona'] == 78) & (x['salt'] == 0) & (x['ph'] == 7)
                             & (x['charged'] == 0) & (x['temp'] == 70)),
}

N_ENSEMBLE = 4          # bootstrap forests, as in Phase 3
DEFAULT_LEAVES = [1, 5, 20]
DEFAULT_NOISE = [0.0, 0.1, 0.2]


class Phase4Experiment(ActiveLearningExperiment):
    """Active learning with selectable ensemble members and noisy acquisitions.

    The evaluated model is always a single chain, exactly as in Phases 1 and 3,
    so learning curves stay comparable; the ensemble only scores candidates.
    """

    def __init__(self, *args, member='forest', score='entropy', label_noise=0.0,
                 n_targets=4, **kwargs):
        self.member = member
        self.score = score
        self.label_noise = label_noise
        self.n_targets = n_targets
        kwargs.setdefault('strategy', 'phase4')
        ActiveLearningExperiment.__init__(self, *args, **kwargs)
        self._noise_rng = np.random.RandomState(
            (0 if self.random_state is None else self.random_state) + 31337)
        self.noise_flips_ = 0

    # -- acquisition -------------------------------------------------------
    def _acquire(self):
        if self.score == 'random':
            return self._rng.randint(len(self.x_test[-1]))
        if self.member == 'single':
            h = entropy(self.fits[-1].predict_full_proba(self.x_test[-1]), axis=1)
            self._log_acquisition(total=h, epistemic=None, aleatoric=None,
                                  idx=int(np.argmax(h)))
            return int(np.argmax(h))

        if self.member == 'tree':
            probs = self.fits[-1].per_tree_full_proba(self.x_test[-1])
        else:
            probs = self._bootstrap_member_probs()
        total = entropy(probs.mean(axis=0), axis=1)
        aleatoric = entropy(probs, axis=2).mean(axis=0)
        epistemic = total - aleatoric
        score = total if self.score == 'entropy' else epistemic
        idx = int(np.argmax(score))
        self._log_acquisition(total=total, epistemic=epistemic,
                              aleatoric=aleatoric, idx=idx)
        return idx

    def _bootstrap_member_probs(self):
        """Phase 3's ensemble, reproduced exactly: same seeds, same resamples."""
        x_tr, y_tr = self.x_train[-1], self.y_train[-1]
        probs = []
        for m in range(self.n_ensemble):
            est = self.ensemble_factory(m)
            n = len(x_tr)
            rs = np.random.RandomState(
                (0 if self.random_state is None else self.random_state)
                + 7919 * m + 104729 * len(self.fits))
            idx = rs.randint(0, n, n)
            est.fit(x_tr.iloc[idx], y_tr.iloc[idx])
            probs.append(est.predict_full_proba(self.x_test[-1]))
        return np.stack(probs)

    # -- noisy acquisition -------------------------------------------------
    def _augment_train(self, i):
        """Append the acquired point, corrupting only the *recorded* label.

        self.y_test is left untouched, so every error metric is measured against
        the clean ground truth no matter how noisy the lab is assumed to be.
        """
        row = self.y_test[-1].iloc[i:i + 1]
        if self.label_noise > 0.0:
            flips = self._noise_rng.rand(self.n_targets) < self.label_noise
            if flips.any():
                row = row.copy()
                row.iloc[0, :] = np.where(flips, 1 - row.iloc[0].values, row.iloc[0].values)
                self.noise_flips_ += int(flips.sum())
        self.x_train.append(pd.concat((self.x_train[-1], self.x_test[-1].iloc[i:i + 1])))
        self.y_train.append(pd.concat((self.y_train[-1], row)))
        self.x_test.append(self.x_test[-1].drop(self.x_test[-1].index[i]))
        self.y_test.append(self.y_test[-1].drop(self.y_test[-1].index[i]))


def arm_spec(arm):
    """'forest_bald_l5' -> ('forest', 'bald', 5); 'random' -> ('single','random',None)."""
    if arm == 'random':
        return 'single', 'random', None
    parts = arm.split('_')
    leaf = int(parts[-1][1:])
    return parts[0], parts[1], leaf


def arms_for(leaves):
    arms = []
    for leaf in leaves:
        arms.append(f'random_l{leaf}')
        for member in ('single', 'forest', 'tree'):
            arms.append(f'{member}_entropy_l{leaf}')
            if member != 'single':
                arms.append(f'{member}_bald_l{leaf}')
    return arms


def run_one(case, arm, seed, noise, budget=None, n_estimators=200):
    member, score, leaf = arm_spec(arm)
    if arm.startswith('random'):
        member, score, leaf = 'single', 'random', int(arm.split('_l')[1])

    x = data.x
    y = data.y.filter(TARGETS, axis=1).replace(-1, 0)
    mask = CASES[case](x)
    k = budget if budget is not None else int(mask.sum()) - 1

    exp = Phase4Experiment(
        make_fast_chain(seed, min_samples_leaf=leaf, n_estimators=n_estimators),
        x[~mask], x[mask], y[~mask], y[mask], k,
        evaluators=[hamming_loss, error],
        verbose=0, random_state=seed, evaluate_train=False,
        n_ensemble=N_ENSEMBLE,
        ensemble_factory=lambda m: make_fast_chain(
            seed + 10000 * m, min_samples_leaf=leaf, n_estimators=n_estimators),
        member=member, score=score, label_noise=noise, n_targets=len(TARGETS),
    ).run()

    res = exp.results_.copy()
    res.insert(0, 'case', case)
    res.insert(1, 'arm', arm)
    res.insert(2, 'member', member)
    res.insert(3, 'score', score)
    res.insert(4, 'min_samples_leaf', leaf)
    res.insert(5, 'noise', noise)
    res.insert(6, 'seed', seed)
    res['n_target'] = int(mask.sum())
    res['noise_flips'] = exp.noise_flips_
    return res


def _task(args):
    case, arm, seed, noise, budget = args
    t = time.time()
    df = run_one(case, arm, seed, noise, budget)
    return df, time.time() - t


def summarise(df):
    rows = []
    keys = ['case', 'arm', 'member', 'score', 'min_samples_leaf', 'noise', 'seed']
    for key, g in df.groupby(keys):
        g = g.sort_values('round')
        err = g['full_test_error'].values
        held = g['test_error'].values            # points not yet acquired
        below = np.where(err <= 0.05)[0]
        zero = np.where(err == 0.0)[0]
        rows.append(dict(zip(keys, key)) | {
            'alc_error': float(err.mean()),
            'alc_holdout_error': float(np.nanmean(held)),
            'error_at_0': float(err[0]),
            'final_error': float(err[-1]),
            'rounds_to_05': int(below[0]) if len(below) else np.nan,
            'rounds_to_0': int(zero[0]) if len(zero) else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--cases', nargs='*', default=list(CASES), choices=list(CASES))
    ap.add_argument('--leaves', nargs='*', type=int, default=DEFAULT_LEAVES)
    ap.add_argument('--noise', nargs='*', type=float, default=DEFAULT_NOISE)
    ap.add_argument('--arms', nargs='*', default=None,
                    help='explicit arm names, e.g. single_entropy_l1 forest_bald_l1')
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=1, help='parallel worker processes')
    ap.add_argument('--out', default='phase4')
    args = ap.parse_args()

    arms = args.arms if args.arms else arms_for(args.leaves)
    seeds = list(range(1000, 1000 + args.seeds))
    tasks = [(case, arm, seed, noise, args.budget)
             for case in args.cases for arm in arms
             for noise in args.noise for seed in seeds]

    print(f'{len(tasks)} runs: {len(args.cases)} cases x {len(arms)} arms x '
          f'{len(args.noise)} noise levels x {len(seeds)} seeds, {args.jobs} workers',
          flush=True)

    frames, t_all = [], time.time()
    done = 0
    if args.jobs <= 1:
        for task in tasks:
            df, dt = _task(task)
            frames.append(df); done += 1
            print(f'[{done}/{len(tasks)}] {task[0]:12s} {task[1]:20s} '
                  f'noise={task[3]:.2f} seed={task[2]} {dt:6.1f}s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(_task, t): t for t in tasks}
            for fut in as_completed(futures):
                task = futures[fut]
                df, dt = fut.result()
                frames.append(df); done += 1
                print(f'[{done}/{len(tasks)}] {task[0]:12s} {task[1]:20s} '
                      f'noise={task[3]:.2f} seed={task[2]} {dt:6.1f}s', flush=True)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(OUTPUTPATH, f'{args.out}.csv'), index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(OUTPUTPATH, f'{args.out}_summary.csv'), index=False)

    print(f'\ntotal wall time {(time.time() - t_all) / 3600:.2f} h')
    print(summary.groupby(['min_samples_leaf', 'noise', 'arm'])['alc_error']
          .mean().round(4).to_string())


if __name__ == '__main__':
    main()
