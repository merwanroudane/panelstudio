**Which ARDL model?**

| Your question or your data | Page |
|---|---|
| A common long run, own short-run dynamics, independent units | PMG, MG and DFE |
| Do increases and decreases have different effects? | Nonlinear ARDL |
| Smooth structural change of unknown date | Fourier ARDL |
| Units hit by common shocks | CS-ARDL, CS-DL, CS-ECM |
| Common factors with unit roots, or common break dates | CCE: I(1) factors, breaks |
| Effects that differ over the distribution of the outcome | In the family Panel quantile: Panel quantile ARDL; Quantile CS-ARDL and CS-DL |
| Few units and many periods, a result for each unit | SUR-ARDL and bounds tests |
| Moderate T, worries about small-sample bias | Bias-corrected ARDL; Long run in short panels |
| Every variable may adjust to the long run | Long-run estimators (System PMG) |
| An inverted U, as in the environmental Kuznets curve | Polynomial long run |
| Coefficients that drift over time | Time-varying mean group |

**The usual order of work**

1. Dependence between the units and equality of the slopes, in the part "Before the model".
2. Unit roots, in the same part. ARDL models accept I(0) and I(1) variables, but not I(2).
3. Cointegration.
4. Lag length, then the model. The Hausman test compares PMG and DFE with MG.
5. Residual tests, on the last tab of each model page, and Granger causality.

**Choices worth knowing**

- *Averages over units.* PMG and MG report the mean of the unit coefficients. Its standard error comes from their spread over units.
- *Lags of the cross-section averages.* The default is the cube root of the number of periods. Short panels may need fewer.
- *Fourier frequency.* It can be fixed or chosen by the smallest sum of squared residuals. The tests of the Fourier terms take the chosen frequency as given.
- *Bootstrap results* depend on the random seed, which is an option on each page. The export stores it with the other options.
