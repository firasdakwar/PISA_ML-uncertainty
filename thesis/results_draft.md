# Results

Unless stated otherwise, the uncertainty results use an ensemble of 50 classifier chains with a minimum leaf size of 2. Each chain is trained on its own bootstrap resample of the data. Every link in a chain is a random forest, and the number of trees per forest is 25 unless stated otherwise; it is varied in Sections 4, 6 and 8. Phase error is the share of points for which the predicted combination of phases is not exactly right. Uncertainty is given in bits. All p-values come from two-sided Wilcoxon signed-rank tests and are not corrected for multiple comparisons.

## 1. Reproduction of the baseline models

The random forest chain of Lu et al. was reproduced closely. Its phase error was 0.208 in interpolation (30 random folds) and 0.267 in extrapolation (29 held-out monomer pairs), and its extrapolation log loss was 1.59 bits (Table 1). The published extrapolation values are 0.27 and 1.6 bits. As in the original study, the random forest had the lowest phase error of the four models in both settings.

**Table 1.** Reproduced test performance, averaged over folds.

| Model | Phase error, interpolation | Phase error, extrapolation | Log loss, interpolation | Log loss, extrapolation |
|---|---|---|---|---|
| Logistic regression | 0.597 | 0.648 | 2.40 | 3.30 |
| GAM | 0.279 | 0.364 | 1.29 | 2.46 |
| RuleFit | 0.221 | 0.349 | 1.02 | 2.40 |
| Random forest | 0.208 | 0.267 | 1.15 | 1.59 |

One result differed from the original study: the extrapolation log loss of logistic regression was 3.30 bits, compared with about 2.7 bits read from the published figure. This model is not used in the analyses below.

The 50-chain ensemble was about as accurate as the single random forest chain on new monomer pairs, with a phase error of 0.266 compared with 0.262 when both were run in the same evaluation. In interpolation it was slightly less accurate (0.228 compared with 0.204). It was also underconfident, with an expected calibration error of 0.145 in interpolation and 0.121 in extrapolation, compared with 0.069 and 0.111 for the single chain (Figure 1, top).

## 2. Total uncertainty identifies unreliable predictions

Total uncertainty was higher where predictions were more likely to be wrong. When the most uncertain predictions were rejected first, the average error of the remaining predictions (the area under the rejection curve) was 0.099 in interpolation and 0.209 in extrapolation. Random rejection would give 0.228 and 0.332 (Figure 1, bottom).

Total uncertainty also responded to unfamiliar chemistry. For the same 184 points, it rose from 1.54 bits when other points of the monomer pair were available for training to 1.97 bits when the whole pair was held out. The increase occurred in 20 of 29 pairs (p = 0.002).

Within phase diagrams, uncertainty was highest near phase boundaries. Aleatoric uncertainty averaged 1.09 bits for points whose three nearest neighbours all had the same phase as the point itself, and 1.75 bits for points whose neighbours all had a different phase (Spearman correlation with the share of differing neighbours 0.46, n = 399). Epistemic uncertainty rose as well, from 0.14 to 0.20 bits, so proximity to a boundary did not affect the aleatoric part alone.

**Figure 1.** Calibration (top) and rejection (bottom) of the ensemble in interpolation and extrapolation. In the rejection plots, a curve that falls faster indicates a better ranking of unreliable predictions. *(File: uq_reliability_leaf2)*

## 3. With 25 trees per forest, epistemic uncertainty is a poor guide

Epistemic uncertainty did not increase for new monomer pairs. It changed from 0.18 bits when the pair was seen to 0.15 bits when it was held out, and rose in only 8 of 29 pairs (p = 0.053). Aleatoric uncertainty absorbed the increase instead, rising from 1.36 to 1.82 bits (21 of 29 pairs, p < 0.001).

Epistemic uncertainty was also almost unrelated to error on held-out pairs (Spearman correlation 0.03, compared with 0.28 for total uncertainty). Its area under the rejection curve in extrapolation was 0.296, clearly worse than the 0.209 of total uncertainty (95% interval of the difference 0.028 to 0.130, resampling monomer pairs).

The same weakness appeared when uncertainty was used to choose experiments. In three active learning case studies, selection by epistemic uncertainty gave a higher error than selection by total uncertainty in every case and for every one of the 10 seeds (p = 0.002 in each case; Table 2, 25 trees). Total uncertainty outperformed random selection for HPMA/CysMA and HPMA/GMA (p = 0.004 for both) but not detectably for MEMA/GMA (p = 0.43). Epistemic selection outperformed random selection only for HPMA/CysMA (p = 0.03), and was worse than random for MEMA/GMA (p = 0.01).

**Table 2.** Phase error averaged over the active learning curve, for all points of the target phase diagram (mean of 10 seeds; lower is better). The final column gives the p-value for epistemic compared with total selection.

| Case | Trees per forest | Random | Total | Epistemic | p |
|---|---|---|---|---|---|
| HPMA/CysMA | 1 | 0.324 | 0.261 | 0.250 | 0.19 |
| | 5 | 0.320 | 0.236 | 0.243 | 0.19 |
| | 25 | 0.320 | 0.232 | 0.269 | 0.002 |
| MEMA/GMA | 1 | 0.314 | 0.296 | 0.293 | 0.56 |
| | 5 | 0.300 | 0.279 | 0.307 | 0.06 |
| | 25 | 0.296 | 0.283 | 0.372 | 0.002 |
| HPMA/GMA | 1 | 0.305 | 0.247 | 0.242 | 0.32 |
| | 5 | 0.295 | 0.230 | 0.262 | 0.02 |
| | 25 | 0.293 | 0.222 | 0.312 | 0.002 |

The ranking was similar with a minimum leaf size of 5. Total uncertainty then outperformed random selection in all three cases (p ≤ 0.006). Epistemic selection remained worse than total for MEMA/GMA and HPMA/GMA (p = 0.002 for both), but was level with it for HPMA/CysMA (p = 0.43).

## 4. Averaging trees within members hides epistemic uncertainty

Each ensemble member is itself a random forest, so differences between trees are averaged out before the members are compared. To test whether this suppresses epistemic uncertainty, the analyses were repeated with 1 and 5 trees per forest.

**Response to new monomers.** With one tree per forest, epistemic uncertainty rose from 1.16 to 1.56 bits when the monomer pair was held out (22 of 29 pairs, p < 0.001). This is an increase of 35% (95% interval 17% to 58%). With 5 trees the increase was 12% (p = 0.02), and with 25 trees there was a decrease of 17% (Figure 2a). Error on held-out pairs varied little between the three designs (0.257, 0.273 and 0.267 for 1, 5 and 25 trees).

**Artificial stress test.** The monomer descriptors of held-out points were scaled away from the training mean, producing inputs that are deliberately unlike any training data and not chemically realistic. At a scaling factor of 20, epistemic uncertainty had risen from 1.47 to 2.24 bits with one tree and from 0.46 to 0.57 bits with 5 trees (p < 0.001 for both). With 25 trees it did not change significantly (0.18 to 0.16 bits, p = 0.23; Figure 2b). The response levelled off at a factor of about 5 to 10.

**Choice of experiments.** The disadvantage of epistemic selection shrank as the number of trees was reduced, in all three cases (Table 2, Figure 2c–e). With one tree, epistemic and total selection did not differ significantly (p ≥ 0.19), and epistemic selection outperformed random selection for HPMA/CysMA (p = 0.004) and HPMA/GMA (p = 0.002), though not significantly for MEMA/GMA (p = 0.09).

Changing the number of trees also changes the model being evaluated. The paper's random forest was therefore trained on the experiments chosen by each design, giving a common measure of their value. Experiments chosen by epistemic uncertainty gave a lower error with one tree than with 25 trees in all three cases, by 0.038 for HPMA/CysMA, 0.095 for MEMA/GMA and 0.066 for HPMA/GMA (p ≤ 0.01). The improvement therefore reflects better experiments, not only a different model.

**Relation to total uncertainty.** With one tree per forest, epistemic uncertainty made up 78% of total uncertainty and ranked points almost identically to it (Spearman correlation 0.97). The two selection methods therefore use nearly the same information in this design.

**Figure 2.** Averaging trees within ensemble members hides epistemic uncertainty. Ensembles of 50 classifier chains with 1, 5 or 25 trees per forest. (a) Change in mean epistemic uncertainty when a monomer pair is held out of training rather than seen (29 pairs; bars are 95% bootstrap intervals over pairs). (b) Mean epistemic uncertainty as monomer descriptors are scaled away from the training mean, relative to the unscaled inputs. (c–e) Phase error averaged over the active learning curve (10 seeds; bars are 95% confidence intervals over seeds). The error axis starts at 0.20. *(File: uq_trees_central)*

## 5. Bootstrap resampling draws epistemic selection towards its own picks

With 25 trees per forest, epistemic selection tended to choose experiments close to those it had already chosen. During the first third of each case study, the distance from a new pick to the nearest acquired point was 42% to 49% of the average for the available candidates.

Bootstrap resampling contributed to this pattern. A newly added point enters only about 63% of the resamples, so members trained with and without it can disagree about nearby conditions. When single points were added to the training data, epistemic uncertainty rose by 0.07 to 0.13 bits at the closest points and by 0.02 to 0.04 bits at the most distant ones. Whether a member had seen the new point accounted for roughly 70% to 87% of the increase at the closest points.

When all members were trained on the full data, the clustering disappeared and the relative distance became 88% to 114%. The chosen experiments also improved: the paper's random forest trained on them had a lower error in all three cases, by 0.043 to 0.065 (p ≤ 0.01). In the error of the ensemble itself, however, epistemic selection remained worse than total selection in every case (Table 3). Resampling therefore explains part of the disadvantage of epistemic selection in the 25-tree design, but not all of it.

**Table 3.** Phase error averaged over the active learning curve when every member is trained on the full data (25 trees per forest, mean of 10 seeds). The final column gives the p-value for epistemic compared with total selection.

| Case | Random | Total | Epistemic | p |
|---|---|---|---|---|
| HPMA/CysMA | 0.309 | 0.219 | 0.288 | 0.002 |
| MEMA/GMA | 0.293 | 0.257 | 0.341 | 0.004 |
| HPMA/GMA | 0.270 | 0.217 | 0.248 | 0.010 |

## 6. Epistemic selection has no advantage when some results are wrong

Epistemic selection should be most useful when some experiments give unreliable results, because it is meant to ignore uncertainty that further experiments cannot remove. This was tested by simulating laboratory errors. In each run, a connected third of the target phase diagram, placed at random, was made unreliable. Each experiment chosen there had a 50% chance of returning a wrong phase, so about 17% of recipes were expected to be wrong overall. The models were trained on the returned phases and scored against the true ones. The criterion for an advantage was fixed before the runs: a lower ensemble error than total selection, with p < 0.05, in at least two of the three cases.

Epistemic selection did not meet this criterion with any number of trees (Table 4). With one tree per forest it did not differ significantly from total selection (p ≥ 0.06). It was significantly worse in two cases with 5 trees and in all three cases with 25 trees. The gap between the two methods did not change significantly from the error-free runs in any of the nine comparisons (p ≥ 0.13). Total selection still outperformed random selection in all nine (p ≤ 0.02).

**Table 4.** Phase error against the true phases, averaged over the active learning curve, when some experiments return a wrong phase (mean of 20 seeds for 1 and 5 trees and 10 seeds for 25 trees; lower is better). The final column gives the p-value for epistemic compared with total selection.

| Case | Trees per forest | Random | Total | Epistemic | p |
|---|---|---|---|---|---|
| HPMA/CysMA | 1 | 0.389 | 0.311 | 0.298 | 0.08 |
| | 5 | 0.382 | 0.296 | 0.314 | 0.02 |
| | 25 | 0.389 | 0.322 | 0.345 | 0.04 |
| MEMA/GMA | 1 | 0.385 | 0.342 | 0.355 | 0.06 |
| | 5 | 0.370 | 0.334 | 0.349 | 0.20 |
| | 25 | 0.346 | 0.312 | 0.427 | 0.002 |
| HPMA/GMA | 1 | 0.409 | 0.350 | 0.345 | 0.22 |
| | 5 | 0.396 | 0.321 | 0.351 | < 0.001 |
| | 25 | 0.390 | 0.296 | 0.367 | 0.004 |

To see how the errors affected uncertainty, two ensembles were trained on the same recipes, one with the true phases and one with the returned phases. In the unreliable region, 55% to 90% of the added uncertainty was aleatoric. Epistemic uncertainty also rose there, significantly in eight of the nine comparisons (p ≤ 0.04). Epistemic selection consequently did not reliably avoid the region. During the first third of each run, it chose significantly fewer experiments there than total selection in only one of the nine comparisons (HPMA/GMA with one tree, 39% compared with 45%, p = 0.03).

## 7. The ensemble did not improve on the original model

The ensemble was built to separate the two types of uncertainty, not to increase accuracy, and it did not outperform the original random forest chain on any measure in Table 5.

**Table 5.** The original random forest chain compared with the 50-chain ensemble (25 trees per forest), in the same evaluation. Lower is better for every measure.

| Measure | Original, interpolation | Ensemble, interpolation | Original, extrapolation | Ensemble, extrapolation |
|---|---|---|---|---|
| Phase error | 0.204 | 0.228 | 0.262 | 0.266 |
| Expected calibration error | 0.069 | 0.145 | 0.111 | 0.121 |
| Area under the rejection curve (total uncertainty) | 0.083 | 0.099 | 0.204 | 0.209 |

The original active learning method, in which a single random forest chain chooses experiments by its own total uncertainty, was also not improved upon. Its phase error averaged over the learning curve was 0.164 for HPMA/CysMA, 0.197 for MEMA/GMA and 0.201 for HPMA/GMA. The corresponding errors for the ensemble with total selection were 0.232, 0.283 and 0.222 (p = 0.002, 0.002 and 0.049). The original method outperformed random selection for HPMA/CysMA (0.213, p = 0.01) and HPMA/GMA (0.242, p = 0.04), but not detectably for MEMA/GMA (0.209, p = 0.77).

Part of this difference comes from the model being scored. When the original random forest was instead trained on the experiments chosen by the ensemble's total uncertainty, its error was 0.189, 0.225 and 0.202. This was still higher than with its own choices for HPMA/CysMA (p = 0.002) and MEMA/GMA (p = 0.004), but not for HPMA/GMA (p = 0.77).

## 8. Total uncertainty is the more dependable choice

Total uncertainty was not significantly worse than random selection in any case or design tested, with or without simulated errors, and it was less affected by the ensemble design. Between 1 and 25 trees per forest, its error in the error-free runs changed by 0.013 to 0.029, compared with 0.019 to 0.079 for epistemic uncertainty.

The best epistemic design also did not improve on total uncertainty. Compared with total selection using 25 trees, epistemic selection using one tree had a higher ensemble error for HPMA/CysMA (0.250 compared with 0.232, p = 0.004) and HPMA/GMA (0.242 compared with 0.222, p = 0.02). For MEMA/GMA the difference was not significant (0.293 compared with 0.283, p = 0.23). When the paper's random forest was trained on the chosen experiments, the two approaches did not differ significantly in any case (p ≥ 0.13).

Two features of the data limit how far these results generalise. The active learning results cover three case studies, and the seeds measure variation in the model, not variation between chemistries. In addition, 14 of the 29 held-out monomer pairs had descriptors very close to those of a pair in the training data (mean standardised distance below 0.2), so the extrapolation results describe a mixture of nearly familiar and clearly unfamiliar chemistry.
