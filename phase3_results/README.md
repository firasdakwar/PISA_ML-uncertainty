# Phase 3 — does separating epistemic from aleatoric uncertainty improve acquisition?

**Result: no. BALD is significantly worse than the paper's max-entropy strategy,
and worse than random selection. Ensembling alone changes nothing.**

Phase 2 found that the random forest's predicted entropy ranks error poorly under
extrapolation (Spearman ρ = 0.300, weakest of the four models, and non-monotone in
the top quintile). The hypothesis was that total entropy conflates *epistemic*
uncertainty (reducible by experiment) with *aleatoric* uncertainty (not), so
ranking by the epistemic part alone should acquire better points. It does not.

## How to reproduce

```
python active_learning_evaluation.py --seeds 5 --strategies bald ensemble_entropy \
    --n-ensemble 4 --out phase3
```

~2 h 10 m single-process. Combine with `output/active_learning.csv` from Phase 1
for the max_entropy and random arms.

## Strategies

With an ensemble of M models giving joint phase distributions p_m:

| | score | meaning |
|---|---|---|
| `max_entropy` | H(p) from one model | the paper's strategy (eq. 16) |
| `random` | — | Phase 1 control |
| `ensemble_entropy` | H(mean_m p_m) | isolates *ensembling* from *decomposing* |
| `bald` | H(mean_m p_m) − mean_m H(p_m) | mutual information: epistemic only |

M = 4 members fitted on bootstrap resamples of the current training set. The
*evaluated* model is a single forest seeded as in Phase 1, so round-0 metrics are
identical across arms and all comparisons are paired on seed.

## Results

Area under the full-phase error curve (lower is better), 5 shared seeds:

| case | random | max_entropy | ensemble_entropy | bald |
|---|---|---|---|---|
| PHPMA-PCysMA | 0.2273 | **0.1653** | 0.1822 | 0.2843 |
| PHPMA-PGMA | 0.2464 | **0.2073** | 0.2074 | 0.3150 |
| PMEMA-PGMA | **0.1811** | 0.2041 | 0.2195 | 0.2361 |

Experiments to reach ≤5% error:

| case | random | max_entropy | ensemble_entropy | bald |
|---|---|---|---|---|
| PHPMA-PCysMA | 15.0 | **9.8** | 11.2 | 17.4 |
| PHPMA-PGMA | 32.2 | **26.0** | 27.8 | 37.6 |
| PMEMA-PGMA | 18.2 | **14.8** | 16.2 | 20.4 |

Paired t-tests against max_entropy (n = 5):

| case | strategy | Δ area | wins | p |
|---|---|---|---|---|
| PHPMA-PCysMA | ensemble_entropy | +0.0169 | 1/5 | 0.058 |
| PHPMA-PCysMA | bald | **+0.1190** | 0/5 | **0.015** |
| PHPMA-PGMA | ensemble_entropy | +0.0001 | 3/5 | 0.995 |
| PHPMA-PGMA | bald | **+0.1076** | 0/5 | **0.0004** |
| PMEMA-PGMA | ensemble_entropy | +0.0154 | 1/5 | 0.205 |
| PMEMA-PGMA | bald | +0.0320 | 1/5 | 0.162 |

### Reading

1. **BALD loses, decisively.** It is worse than max entropy on all three cases,
   significantly so on two, and never wins a single seed on those two. It is also
   worse than *random* on all three. Acquiring purely by epistemic uncertainty
   costs roughly 8 extra experiments on PHPMA-PCysMA and 11 on PHPMA-PGMA.
2. **Ensembling alone buys nothing.** `ensemble_entropy` tracks `max_entropy`
   almost exactly (Δ = +0.0001 on PHPMA-PGMA). So the four extra model fits per
   round are wasted; the gap between `bald` and `max_entropy` is entirely due to
   the decomposition, not to the ensemble.

### Why BALD fails here

The epistemic term is tiny relative to the aleatoric one — mean epistemic ≈ 0.12
against mean aleatoric ≈ 1.3, roughly 8% of total entropy. Ranking by it means
ranking by a small, noisy residual. Worse, epistemic uncertainty is highest where
training data is *sparsest*, which in this phase space means far from the
decision boundaries. Those points are cheap to predict once seen but teach little
about where the boundary lies, whereas total entropy is high precisely *at* the
boundary — which is what the paper's prose claims, and what the Phase 1 numbers
support.

A prior methodological finding worth recording: ensembling over **random seeds
only** produces mean epistemic ≈ 0.006 against aleatoric ≈ 1.38 — about 0.4% of
total, pure noise. A 200-tree forest is too stable for seed variation to express
epistemic uncertainty at all. Bootstrap resampling of the training set raised the
epistemic term roughly 20-fold and was necessary before the decomposition meant
anything. Deep-ensemble-style seed variation is not a usable epistemic estimator
on this problem.

## Caveats

- n = 5 seeds (Phase 1 used 10). The BALD losses are large and consistent
  (0/5 seed wins on two cases), so this is not a power problem, but the
  `ensemble_entropy` ≈ `max_entropy` conclusion would benefit from more seeds.
- M = 4 ensemble members. A larger ensemble would estimate the epistemic term
  more precisely; it would not change that the term is ~8% of total entropy.
- Only one epistemic estimator was tested (bootstrap bagging + mutual
  information). Other decompositions exist and could behave differently.

## What this means

The paper's max-entropy acquisition is, on this problem, better than the obvious
principled alternative. Phase 1 showed it beats random by 17–23%; Phase 3 shows
that trying to improve it by isolating reducible uncertainty makes it worse. The
limitation found in Phase 2 — that RF entropy ranks error poorly under
extrapolation — is real, but epistemic/aleatoric separation is not the remedy.
