**Which static or dynamic model?**

| Your question or your data | Page |
|---|---|
| Are there unit effects, period effects, or one common line? One regression for all units? | Pooled, fixed or random? |
| Effect of variables that change over time, effects of the units held fixed | Fixed, random, pooled |
| Effect of a variable that is constant within each unit | Regressors constant over time |
| Errors correlated over time and between units | GLS, PCSE, Driscoll-Kraay, AR(1) |
| Slopes that differ between units | Random and unit-specific slopes |
| Units that grow at their own pace, and regressors that follow that growth | Fixed effects, individual slopes |
| Do rises and falls have different effects? | Asymmetric fixed effects |
| Effects that move over time, or shift at unknown dates | Coefficients over time; Breaks and outliers by indicators |
| Effects over the distribution of the outcome | The family Panel quantile |
| A few rows drive the result | Outliers and influence; Robust estimation |
| Collinear regressors, or very many controls | Multicollinearity; Ridge, lasso, double selection |
| A regressor that reacts to the outcome | Instrumental variables |
| No convincing instrument | Doubtful or missing instruments |
| The past of the outcome matters, few periods | Dynamic panel GMM; Bias correction and likelihood |
| Many instruments, or common shocks in a dynamic model | Common factors, chosen instruments |
| Persistence close to a unit root | Anderson-Hsiao and Han-Phillips |

**The usual order of work for a static model**

The tests of steps 1 and 2 are here and in the part "Before the model".

1. Effects: F and LM tests. Then the clustered Mundlak test, which stays valid when the classical Hausman test does not, and poolability.
2. Collinearity, outliers, equality of the slopes, dependence between units.
3. The model, with standard errors that fit the tests.
4. Residual diagnostics. If the serial correlation is strong, think of a dynamic model.

**The usual order of work for a dynamic model**

1. Classify each regressor: strictly exogenous, predetermined or endogenous. This decides which lags are valid instruments.
2. Keep the instruments few: collapse them, curtail the lags, or use principal components. There should be clearly fewer instruments than units.
3. Check that the coefficient of the lagged outcome lies between LSDV and pooled OLS.
4. AR(2) and the portmanteau tests must not reject. The first-order test should.
5. Hansen test, and its difference for each subset of instruments. A p-value close to one is a warning, not a success.
6. Strength: the conditional first-stage F of each equation. Then repeat the estimate with other sets of instruments.
7. Compare difference with system GMM by the generalised Hausman test and the selection criteria, and with the bias-corrected estimators, which need no instruments.

**Choices worth knowing**

- *Fixed or random effects.* The classical Hausman test needs independent errors with one variance, and its variance is sometimes unusable. The page "Pooled, fixed or random?" adds the overidentification test (`xtoverid`), the Mundlak test, versions that resist outliers or use the bootstrap, and shows which regressors and units drive the decision.
- *Individual slopes.* The test of fixed effects against individual slopes asks whether the coefficients change, not only whether the slopes differ. Every own slope costs one more period per unit.
- *Two-way models.* Fixed and random effects of the periods are on the linear page, and the residual tests accept both.
- *Clusters.* Clustered errors rely on many clusters. With few, use the wild bootstrap of the linear page.
- *Two-step GMM.* Its uncorrected standard errors are too small. The default is the Windmeijer correction; the doubly corrected version also covers misspecified moments.
- *Ridge and lasso.* Penalised coefficients are biased on purpose. For inference on one effect, use double selection.
- *Selected breaks and indicators.* Their p-values do not account for the search. The page shows how many indicators chance alone would keep.
- *Bootstrap results* depend on the random seed, which is an option on each page. The export stores it with the other options.
