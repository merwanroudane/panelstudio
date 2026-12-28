**Which VAR model?**

| Your question | Page |
|---|---|
| Many units, few periods, stationary variables | GMM and fixed effects; Random-intercept VAR |
| Only one response matters, or it depends on a state | Local projections |
| Is there a long-run relation? | Cointegration rank of the VAR; Panel VAR, VECM and SVAR |
| Structural shocks when every unit has its own dynamics | Panel VAR, VECM and SVAR |
| Best forecasts, scenarios, variables with bounds | Forecasting panel VAR |
| Persons or firms followed often, each with its own dynamics | Multilevel VAR |
| Are my units dependent on each other? | Dependence in the VAR; Number of common factors |
| Variables in levels, possibly integrated, with common shocks | Fully modified VAR with factors |
| Are the slopes the same in all units? | Mean group and fixed effects |
| Is a shock global or local? | Common and idiosyncratic shocks |
| I have an external instrument for a shock | Proxy and recursive SVAR |
| Does one variable cause another? | Granger causality, common factors |
| Few periods and many units | Hierarchical VAR with factors |
| Do shocks travel between units? | Restriction search (S4); Multicountry index VAR |
| Forecasts and turning points | Multicountry index VAR; Time-varying VAR for forecasting |
| Downside and upside risk, stress tests | Panel quantile VAR, in the family Panel quantile |

Every model here is for panels: several units observed over several periods. Models for a single time series are left out, and so is the global VAR, which links separate country models.

**Choices worth knowing**

- *Hierarchical Bayesian VAR with factors.* The app uses a weakly informative prior for the residual covariance of each unit. A diffuse prior is also available. With factors it can make the covariance of a unit singular; the app then stops with a message.
- *Forecasting panel VAR.* The estimation follows the model of the R package bpvars. The degrees of freedom of one prior are at least the number of regressors, so that the posterior is proper.
- *Local projections in short panels.* Fixed effects are biased when there are few periods. The split-panel jackknife corrects the bias, and the page can show both.
- *Joint Wald tests of the quantile VAR.* When a test has more restrictions than the units can support, its covariance is singular. The app reports the test as not available.
