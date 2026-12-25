# Discussion

This thesis asked whether the uncertainty of tree ensembles can be trusted to guide experiments on new polymer chemistry. For the PISA data studied here, total uncertainty can be trusted within limits: it identified unreliable predictions, rose for new monomer pairs, and was never significantly worse than random selection when used to choose experiments. Epistemic uncertainty could be trusted only when the ensemble was built in a particular way, and even then it offered no clear advantage over total uncertainty.

## Epistemic uncertainty depends on how the ensemble is built

Epistemic uncertainty is meant to express what a model does not know, so it should rise for unfamiliar chemistry. With 25 trees per forest it did not. The model did register the unfamiliar monomers, but the increase appeared as aleatoric uncertainty, which is usually interpreted as unavoidable randomness. With one tree per forest and nearly the same accuracy on new pairs, the increase appeared as epistemic uncertainty instead.

This follows from how the split is calculated. Epistemic uncertainty is measured as disagreement between ensemble members. When a member is a forest, the disagreement between its trees is averaged into a single, less certain prediction. All members then give similar uncertain predictions, and the uncertainty is counted as aleatoric. The labels "aleatoric" and "epistemic" therefore describe the ensemble as much as the chemistry. A high aleatoric value from such a model should not be read as evidence that a synthesis is inherently unpredictable.

Kirsch (2025) described this effect as epistemic uncertainty collapse, and showed in a regression example that the epistemic uncertainty of an ensemble of random forests shrinks as the forests grow. The present results are consistent with that finding and extend it in two ways. They show the effect on a real chemical dataset, and they show that it has practical consequences: it changes which experiments are chosen and how much is learned from them.

## Comparison with earlier work on active learning

Lu et al. (2023) used total uncertainty to choose experiments, describing it as a natural choice. The present results support that choice. They also show that replacing total with epistemic uncertainty, which might seem a more principled option, can make the selection worse than random.

Nguyen et al. (2022) reached a different conclusion. They found that epistemic uncertainty sampling improved on standard entropy sampling, most clearly for decision trees. Three differences may explain this. They used single decision trees rather than ensembles of forests, so the averaging described above did not arise. They considered two classes, whereas the present model predicts 16 combinations of four phases. They also measured epistemic uncertainty by comparing the likelihoods of candidate models, not by the disagreement between ensemble members. The two studies are therefore not in direct conflict. The present findings concern one widely used measure in one family of models, and should not be read as evidence against epistemic uncertainty in general.

With one tree per forest, epistemic selection matched total selection. This does not show that the split itself was useful, because in that design epistemic uncertainty made up most of the total and ranked points almost identically. The most cautious interpretation is that reducing the number of trees removed a disadvantage and did not reveal a new source of information.

## Bootstrap resampling as a second cause

Bootstrap resampling is a common way to create differences between ensemble members. In active learning it has a side effect: a newly acquired point is missing from about a third of the resamples, which creates disagreement around that point. Epistemic selection then favours neighbouring experiments, even though they may add little new information.

Training every member on the full data removed this clustering and improved the chosen experiments, but epistemic selection still performed worse than total selection. Resampling is therefore a contributing cause and not a complete explanation. This experiment also had a side effect of its own. Without resampling, the members differ only through the randomness inside their forests, which makes them more alike and roughly halves epistemic uncertainty. An experiment that resamples only the original data, and always includes the acquired points, would separate the two effects.

No earlier description of this effect in active learning was found in the literature search carried out for this thesis, although that search was not exhaustive.

## Implications for PISA experiments

The results suggest three practical recommendations for using tree ensembles to plan PISA experiments.

1. **Use total uncertainty to choose the next experiment.** It was the more dependable option across the designs tested, and it does not require an ensemble of ensembles.
2. **Do not interpret the aleatoric and epistemic parts separately** without first checking that epistemic uncertainty rises for monomer pairs held out of training. This check is inexpensive and revealed the problem in this work.
3. **If epistemic uncertainty is needed, use a single tree in each member.** This made it respond to unfamiliar monomers.

Total uncertainty also has a use beyond choosing experiments. Rejecting the most uncertain predictions lowered the error of those that remained, including for new monomer pairs. It can therefore help a chemist decide which predictions to rely on and which conditions to test in the laboratory. The probabilities themselves should be treated with more caution, because the ensemble was underconfident.

The benefit of guided selection was not uniform. For MEMA/GMA, total uncertainty did not significantly outperform random selection in the main design. Uncertainty-guided selection should therefore be expected to help in many cases, but not in every one.

## Limitations

**Few case studies.** Active learning was tested on three monomer pairs, two of which contain GMA and two of which contain HPMA. The ten seeds show that the results are stable to randomness in the model, but not that they hold for other chemistries.

**Limited novelty of the held-out pairs.** About half of the held-out monomer pairs had descriptors very close to those of a pair in the training data. The extrapolation results therefore probably underestimate the difficulty of predicting truly new chemistry. The stress test covered more extreme inputs, but these were artificial.

**Simulated selection.** Experiments were chosen from conditions that had already been published. In practice, a chemist could choose conditions that were never reported, and published phase diagrams may concentrate on regions the original authors found interesting.

**Many comparisons.** The p-values were not corrected for multiple testing, so those close to 0.05 are weak evidence. The main conclusion rests on a consistent trend across three ensemble designs and three case studies, not on any single test.

**Order of the analyses.** The effect of the number of trees was examined after the 25-tree results were known, prompted by the work of Kirsch (2025). It should therefore be confirmed on independent data.

**One measure of epistemic uncertainty.** Only the entropy-based split was tested. Its suitability has been questioned on theoretical grounds (Wimmer et al., 2023), and other measures may behave differently.

## Future work

The most direct extension would be to repeat the comparison on further monomer pairs, preferably with new experiments chosen by the model. Two methodological questions also remain open. The first is whether the distance of a candidate from the training data adds useful information to total uncertainty. The descriptor-scaling test suggests that it might, because the uncertainty of the tree ensembles stopped increasing beyond a certain distance. The second is whether models such as Gaussian processes, whose uncertainty is linked directly to distance from the training data, can match the accuracy of tree ensembles on this small dataset.

## Conclusion

Total uncertainty from tree ensembles was a useful guide for choosing PISA experiments and for identifying unreliable predictions on new monomer pairs. Epistemic uncertainty was not dependable in the same way, because averaging trees within ensemble members hid the disagreement on which it relies. How an ensemble is built should therefore be reported and tested before its epistemic uncertainty is used to guide experiments.

## References

- Kirsch, A. (2025). (Implicit) Ensembles of Ensembles: Epistemic Uncertainty Collapse in Large Models. *Transactions on Machine Learning Research*. arXiv:2409.02628
- Lu, Y., Yalcin, D., Pigram, P. J., Blackman, L. D., & Boley, M. (2023). Interpretable Machine Learning Models for Phase Prediction in Polymerization-Induced Self-Assembly. *Journal of Chemical Information and Modeling*, 63, 3288–3306. https://doi.org/10.1021/acs.jcim.3c00460
- Nguyen, V.-L., Shaker, M. H., & Hüllermeier, E. (2022). How to measure uncertainty in uncertainty sampling for active learning. *Machine Learning*, 111, 89–122. https://doi.org/10.1007/s10994-021-06003-9
- Wimmer, L., Sale, Y., Hofman, P., Bischl, B., & Hüllermeier, E. (2023). Quantifying Aleatoric and Epistemic Uncertainty in Machine Learning: Are Conditional Entropy and Mutual Information Appropriate Measures? *Proceedings of the 39th Conference on Uncertainty in Artificial Intelligence*, PMLR 216, 2282–2292.
