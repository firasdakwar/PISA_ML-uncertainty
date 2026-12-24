# Reproduced baseline (Lu et al., JCIM 2023, 63(11), 3288–3306)

Snapshot of the paper's Figure 5 model comparison, reproduced on 2026-12-22.
`output/` is overwritten by every run; this directory is the frozen reference
that later uncertainty work is compared against.

## Contents

| file | what it is |
|---|---|
| `interpolation.csv` | 30-fold uniform CV, 4 models x 3 losses (mean/std, train+test) |
| `extrapolation.csv` | grouped CV, monomer combinations with <= 22 examples as test groups (29 folds) |
| `*.pkl` | full per-split results + fitted estimators; **not in git** (~335 MB each) |
| `environment.txt` | `pip freeze` of the venv that produced these numbers |

## How these were produced

```
py -3.9 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python model_evaluation_interpolation.py
.venv\Scripts\python model_evaluation_extrapolation.py
```

Python 3.9.2 on Windows 11. Run from the repository root: `common.py` resolves
`data/` and `output/` relative to the working directory.

## Test-set results

Interpolation (30-fold):

| model | hamming | 0/1 error | log loss (bit) |
|---|---|---|---|
| LR | 0.217 | 0.597 | 2.398 |
| GAM | 0.092 | 0.279 | 1.290 |
| RuleFit | 0.073 | 0.221 | 1.023 |
| RF | 0.068 | 0.208 | 1.153 |

Extrapolation (29 folds):

| model | hamming | 0/1 error | log loss (bit) |
|---|---|---|---|
| LR | 0.203 | 0.648 | 3.298 |
| GAM | 0.147 | 0.364 | 2.461 |
| RuleFit | 0.148 | 0.349 | 2.396 |
| RF | 0.116 | 0.267 | 1.589 |

Trivial baselines: informed full-phase accuracy 0.4088, informed hamming
accuracy 0.7221, uninformed hamming accuracy 0.5, informed full-phase log loss
2.540 bit. Extrapolation informed baselines (at the corrected `size=22`):
full-phase error 0.5320, log loss 2.6775 bit.

## Agreement with the paper

Every value quoted in the paper's Results reproduces to the stated precision:
log loss 1.02 (RuleFit) / 1.29 (GAM); 0/1 error 0.21 (RF) / 0.28 (GAM); hamming
accuracy 0.93 (RF, RuleFit) / 0.91 (GAM); extrapolation RF 1.6 bit / 0.27 / 0.12;
GAM and RuleFit extrapolation 0/1 ~0.37 and hamming ~0.15; informed baselines
0.41 and 0.72. The fold statistics match Methods exactly: 29 folds, mean train
585.66 (paper 585.65), mean test 6.34 (6.35), smallest train 570 (570).

Figures 6 and 7 also reproduce exactly (all 15 GAM and all 15 random forest
importance scores, to 4 decimals).

## Known deviations

1. **Table 2 (linear model) reproduces only partially.** Variable rankings and
   coefficient signs match, and the worm model matches closely, but sphere and
   vesicle importance magnitudes differ (e.g. sphere `mw_tot_cre` 26.97 here vs
   18.16 published). Most likely `LogisticRegressionCV` selecting a different
   regularisation strength: the paper used scikit-learn 0.23.2, this run used
   1.1.1 as pinned in `requirements.txt`.
2. **Extrapolation log loss for GAM/RuleFit.** The paper's text says both "fail
   to beat the baseline"; the values here (2.461, 2.396) are marginally *below*
   the 2.540 informed baseline. They agree with the bars drawn in Figure 5, so
   this is the authors' conservative reading of overlapping error bars rather
   than a reproduction failure. Per-fold standard deviations are ~3.0.
3. **LR risk ordering.** The paper notes the linear model violates
   train < interpolation < extrapolation for both hamming and 0/1 loss. Only the
   hamming violation reproduces here (0.206 / 0.217 / 0.203); the 0/1 loss is
   monotone (0.573 / 0.597 / 0.648). Possibly related to deviation 1.
4. **RuleFit pool size.** `modules/rules.py` was changed to size its process pool
   to `len(Cs)` (6) rather than the CPU count; verified not to change results.
