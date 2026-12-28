**Which quantile model?**

| Your question or your data | Page |
|---|---|
| Does the mean hide something? Which problems does the panel have? | Do the data need quantiles? |
| Effects over the distribution, units with their own level, quantiles that never cross | Quantiles via moments (MM-QR) |
| The most general additive effects, enough periods | Unit effects at every quantile |
| Few periods, many units | Unit effects at every quantile (jackknife); Koenker (2004) and the lasso |
| Shocks that hit all units in the same period | Period effects, shocks; Interactive effects and factors |
| Effects on the overall distribution, not around the level of each unit | Non-additive effects (Powell); Unconditional quantiles (RIF) |
| A regressor that reacts to the outcome | Instrumental variables, quantiles |
| The past of the outcome matters | Dynamic panels, quantiles; Autoregressive errors |
| Variables that never change over time | Minimum distance; Random effects and latent groups |
| Every unit has its own slopes | Quantiles of the unit slopes; Latent groups of slopes; Quantile CCE |
| Long run and short run | Panel quantile ARDL; Quantile CS-ARDL and CS-DL (dependent units) |
| What happens in the years after a shock | Quantile local projections; Panel quantile VAR |
| Effects that change at a date, or beyond a level | Breaks over time, quantiles; Kinks; Thresholds |
| Low and high values of the regressor act differently | Quantile on quantile |
| Units that influence each other | Network quantile regression |
| Which variable moves first | Causality at quantiles |
| Risk of many return series | Quantile GARCH and VaR |
| The effect of a policy on the low and the high end | Quantile treatment effects |

**The usual order of work**

1. *Before the model.* Shape of the outcome, change of the slopes over the quantiles, unit effects, dependence between units, slope homogeneity, unit roots at quantiles. The page "Do the data need quantiles?" runs all of them, and every model page repeats them for its own variables.
2. *The model.* Start with quantiles via moments and with unit effects at every quantile. Large differences between the two are information: see step 4.
3. *Standard errors.* Clustered by unit is the default. If the units depend on each other, use errors robust to common shocks, period effects or factors.
4. *After the model.* Is the effect the same at all quantiles, is it symmetric, do the scores show serial correlation or dependence, is the functional form right, does one unit drive the result?
5. *Robustness.* The page "All estimators side by side", other quantiles, and the sample without the most influential units.

**Choices worth knowing**

- *Conditional and unconditional quantiles.* With additive unit effects, a high quantile means a high value for that unit, not a high value in the sample. The pages of Powell and of the RIF regression answer the second question.
- *Few periods.* Effects estimated at every quantile bias the slopes when T is small, and the bias is larger in the tails. Compare with the jackknife. As a rough guide, look for at least ten observations beyond the most extreme quantile in the whole sample, and a few in each unit.
- *Quantiles via moments* are precise and never cross, but they assume that the regressors change only the location and the scale. The page tests this assumption.
- *Koenker (2004)* shares the unit effects between the quantiles and shrinks them. The page draws the estimates along the penalty, so that the choice can be judged.
- *Crossing.* Separate regressions may give a lower value at a higher quantile. The share of such cases is reported, and the figures use rearranged quantiles.
- *Many quantiles, many tests.* Nine quantiles and three regressors give 27 p-values. Use the joint tests of the tab "Over the quantiles" before you comment on one of them.
- *Selected breaks, kinks and groups.* Their p-values do not account for the search. The tests before the selection do.
- *Bootstrap results* depend on the random seed. The export stores the options used.
