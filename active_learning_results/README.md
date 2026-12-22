# Phase 1 — active learning vs. random acquisition

Adds the control condition missing from Figure 8 of Lu et al., *J. Chem. Inf. Model.*
2023, 63(11), 3288–3306.

Figure 8 shows one max-entropy trajectory per case study and no comparator, so it
cannot distinguish "the model selects informative experiments" from "error falls
because data was added". This run repeats each case under both acquisition
strategies, paired on the random seed, 10 seeds each.

## How to reproduce

```
python active_learning_evaluation.py --seeds 10 --out active_learning
```

~3 h single-process. Produces `output/active_learning.csv` (per-round curves) and
`output/active_learning_summary.csv` (per-run aggregates), copied here.

## Design

| | |
|---|---|
| Model | `ProbabilisticClassifierChain(RandomForestClassifier(n_estimators=200, min_samples_leaf=1))` |
| Cases | PHPMA-PCysMA (22 pts), PMEMA-PGMA (26), PHPMA-PGMA (44, condition-filtered as in `active_learning_phase_diagrams.ipynb`) |
| Strategies | `max_entropy` (the paper's, eq. 16) and `random` (control) |
| Seeds | 1000–1009, paired: a seed gives an identical round-0 model in both arms |
| Budget | `k = n_target - 1` |
| Metric | `full_test_error` — full-phase 0/1 error on the *initial* held-out set |

`full_test_*` is the only round-comparable metric: `_augment_train` removes acquired
points from the test pool, so `test_*` is measured on a shrinking set.

## Result

Max-entropy acquisition beats random on two of three cases.

| case | metric | max entropy | random | p (paired t) |
|---|---|---|---|---|
| PHPMA-PCysMA | area under error curve | 0.1640 ± 0.0038 | 0.2128 ± 0.0132 | 0.0029 |
| | rounds to ≤5% error | 9.9 ± 0.2 | 14.5 ± 1.4 | 0.0084 |
| PHPMA-PGMA | area under error curve | 0.2010 ± 0.0073 | 0.2419 ± 0.0108 | 0.0189 |
| | rounds to ≤5% error | 25.9 ± 0.9 | 31.5 ± 1.3 | 0.0135 |
| PMEMA-PGMA | area under error curve | 0.1970 ± 0.0051 | 0.2092 ± 0.0155 | 0.518 |
| | rounds to ≤5% error | 15.4 ± 1.2 | 18.4 ± 1.3 | 0.190 |

(± is standard error of the mean over 10 seeds.)

Max entropy reached zero error in every run on all three cases; random did not
reach it within budget for at least one seed on each case.

## Caveats

- On PMEMA-PGMA the max-entropy curve sits *above* random for roughly the first
  five acquisitions before overtaking it — early exploration costs accuracy there.
- n = 10 seeds. The two significant cases survive Wilcoxon as well (p = 0.020,
  0.014), but these are three case studies, not a benchmark.
- The random arm has seed-driven variance; the max-entropy arm is near-deterministic
  given the seed (its only randomness is the forest), which is why its error bands
  are much narrower.

## Agreement with the paper's Figure 8 (max-entropy arm only)

The paper reports no control arm, so only the max-entropy trajectories are
comparable. Figure 8 has no tabulated values; these are the quantitative claims
made in the Results text.

| case | claim | paper | seed 1000 | mean ± s.e.m. |
|---|---|---|---|---|
| PHPMA-PCysMA | initial 0/1 error | 0.77 | 0.773 | 0.773 ± 0.000 |
| | 0/1 error at m=1 | 0.59 | 0.591 | 0.605 ± 0.007 |
| | hamming at m=1 | 0.3 | 0.253 | 0.253 |
| | m to reach 0/1 ≤ 0.05 | 8 | 10 | 9.9 ± 0.2 |
| PMEMA-PGMA | initial 0/1 error | — | 0.731 | 0.731 ± 0.000 |
| | 0/1 error at m=13 | 0.04 | 0.115 | 0.077 ± 0.010 |
| | m to reach 0/1 = 0 | 22 | 23 | 21.9 ± 0.6 |
| PHPMA-PGMA | 0/1 error at m=6 | 0.5 | 0.500 | 0.500 ± 0.014 |
| | m to reach 0/1 = 0 | 33 (¾ × 44) | 31 | 30.6 ± 0.8 |

Two values fall short of the paper: PHPMA-PCysMA reaches ≤0.05 at m=10 rather
than m=8 (best of 10 seeds: m=9), and PMEMA-PGMA at m=13 gives 0.077 rather than
0.04 (best seed reaches ≤0.05 at m=10). Both are consistent with the paper's
single unseeded run being a favourable draw.
