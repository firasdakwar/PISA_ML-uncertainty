# Phase 2 — are the probabilities that drive acquisition trustworthy?

Lu et al. acquire the experiment whose predicted joint phase distribution has the
highest entropy (eq. 16). That is only sensible if the probabilities mean what
they say. The paper reports log loss, which confounds calibration with sharpness,
and never measures calibration directly.

## How to reproduce

```
python calibration_evaluation.py
```

~2 min. Reuses the fitted models in `baseline_results/*.pkl` — no refitting — by
regenerating the (deterministic) fold sequence and pairing fold *i* with
`fitted_[model][i]`. Writes `output/calibration_*.csv` and two figures, copied here.

## What is measured

| quantity | question |
|---|---|
| joint ECE | is an argmax full-phase prediction made with confidence *p* right about *p* of the time? |
| marginal ECE | the same, per morphology |
| overconfidence | mean confidence − accuracy; positive means overconfident |
| ρ(H, error) | Spearman correlation between predicted entropy and being wrong |

ECE uses 10 equal-width bins over out-of-fold predictions (592 points per model
per regime).

## Results

| regime | model | joint ECE | mean conf | accuracy | overconf. | ρ(H, err) |
|---|---|---|---|---|---|---|
| interpolation | LR | 0.090 | 0.392 | 0.404 | −0.012 | 0.508 |
| interpolation | GAM | 0.048 | 0.684 | 0.721 | −0.037 | 0.387 |
| interpolation | RuleFit | 0.038 | 0.794 | 0.779 | +0.016 | 0.459 |
| interpolation | RF | 0.065 | 0.728 | 0.792 | −0.064 | 0.402 |
| extrapolation | LR | 0.085 | 0.485 | 0.462 | +0.023 | 0.436 |
| extrapolation | GAM | 0.174 | 0.789 | 0.614 | **+0.174** | 0.560 |
| extrapolation | RuleFit | 0.205 | 0.809 | 0.603 | **+0.205** | 0.424 |
| extrapolation | RF | 0.109 | 0.612 | 0.663 | −0.051 | **0.300** |

### 1. Calibration collapses under extrapolation

Joint ECE roughly doubles for RF (0.065 → 0.109) and triples or worse for GAM
(0.048 → 0.174) and RuleFit (0.038 → 0.205). GAM and RuleFit become badly
overconfident: they claim ~80% confidence and are right ~60% of the time.

### 2. Random forest is *under*confident, not overconfident

RF is the only model whose confidence sits below its accuracy in both regimes
(−0.064, −0.051). It is the best-calibrated of the strong models under
extrapolation, which is consistent with the paper's choice of RF for the active
learning study — though the paper justified that choice by accuracy, not calibration.

### 3. The acquisition assumption is weakest exactly where it is used

Error rate by predicted-entropy quintile, extrapolation:

| quintile | GAM | LR | RF | RuleFit |
|---|---|---|---|---|
| 1 (least uncertain) | 0.027 | 0.162 | 0.162 | 0.108 |
| 2 | 0.189 | 0.351 | 0.189 | 0.243 |
| 3 | 0.297 | 0.730 | 0.297 | 0.432 |
| 4 | 0.703 | 0.622 | **0.568** | 0.514 |
| 5 (most uncertain) | 0.722 | 0.833 | **0.472** | 0.694 |

RF's curve is **non-monotone**: the points it calls most uncertain are *less*
often wrong than the fourth quintile (0.472 vs 0.568, n≈37 each). Its
entropy–error correlation is the weakest of all four models (ρ = 0.300) and it
is the only model where extrapolation ρ is *lower* than interpolation ρ
(0.402 → 0.300).

So the model used for active learning is the one whose uncertainty ranking is
least informative about error, in the regime where acquisition happens. This is
a direct, measured explanation for the Phase 1 finding that max-entropy
acquisition gives only a 17–23% improvement over random, and none at all on
PMEMA-PGMA.

## Caveats

- 592 out-of-fold points per cell; quintiles hold ~37 points under extrapolation,
  so individual quintile values are noisy. The non-monotonicity is suggestive,
  not established — the ρ values are the more reliable statement.
- ECE with 10 equal-width bins is the standard but bin-count-sensitive choice.
- Calibration here is measured on the full dataset's CV folds, not inside the
  active learning loop where training sets are much smaller. Calibration at
  small *m* is likely worse still.

## What this implies for Phase 3

The fix is not simply "make the probabilities better calibrated". RF is already
the best-calibrated strong model and still has the weakest entropy–error
ranking. Total entropy conflates *epistemic* uncertainty (which more data can
reduce) with *aleatoric* uncertainty (which it cannot), so max-entropy
acquisition spends budget on irreducibly ambiguous points. Separating the two
is the concrete next step for Phase 3.
