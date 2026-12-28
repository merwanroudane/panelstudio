![Panel Studio](docs/images/banner.png)

# Panel Studio

All families of panel data models in one app: static and dynamic, panel ARDL, panel quantile and panel VAR. Upload the data once, run the tests, choose a model, and export the tables and figures.

Developed by **Dr Merwan Roudane** ([merwanroudane920@gmail.com](mailto:merwanroudane920@gmail.com), [github.com/merwanroudane](https://github.com/merwanroudane)).
Everything is computed in Python: Stata and R are not needed. The pages name the Stata and R commands that offer the same methods.

The app joins four studios that are also available on their own: [PanelData Studio](https://paneldatastudio.streamlit.app/), [PanelARDL Studio](https://panelardlstudio.streamlit.app/), PanelQuantile Studio and [PanelVAR Studio](https://pvarstudio.streamlit.app/).

## The five parts

| Part | What it answers |
|---|---|
| **Before the model** | Which family fits the data? Are the units dependent, do the slopes differ, are there unit roots or breaks? |
| **Static and dynamic** | The effect of X on Y: fixed and random effects, instruments, asymmetry, robust and penalised estimation, GMM |
| **Panel ARDL** | Long run and short run: cointegration, PMG, nonlinear, Fourier, SUR and CS-ARDL |
| **Panel quantile** | Effects over the whole distribution, with unit roots, dependence and causality at quantiles |
| **Panel VAR** | Systems of variables: GMM, cointegration, structural shocks, Bayesian and multilevel models, local projections |

The menu on the left shows one part at a time. A page that several studios had in common, such as the unit root tests, appears once.

## A look at the app

| Start | Which family? |
|---|---|
| ![Home page](docs/images/home.png) | ![Advice for every family](docs/images/family.png) |
| **Fixed and random effects** | **CS-ARDL** |
| ![Static models](docs/images/linear.png) | ![CS-ARDL](docs/images/csardl.png) |
| **Quantiles via moments** | **Panel VAR** |
| ![Quantiles](docs/images/mmqr.png) | ![Impulse responses](docs/images/var.png) |

Before the model: every page shows its results and the bar that saves them for an article.

![Within and between](docs/images/within.png)

The pictures use the simulated examples that come with the app.

## Use it in four steps

1. **Load.** Open the page "Data" and upload a file, or load one of the five simulated examples. Check the unit and the time variable. Create logs, differences or growth rates if you need them, and choose the units and the periods.
2. **Choose.** The page "Which family?" runs the tests that separate the families and says where to go. Then pick the family in the menu; each one has its own guide or pre-tests.
3. **Run.** Estimates, tests and figures appear on the same page.
4. **Save.** Press **Word**, **Excel** or **Figures** at the top of the results, or use the button under a single table or figure.

## Run it on your computer

Python 3.11 or later:

```
pip install -r requirements.txt
streamlit run app.py --server.address localhost
```

The app opens at http://localhost:8501. With `--server.address localhost` only your own computer can open it.

## Deploy it on Streamlit Community Cloud

1. Put the folder in a GitHub repository, sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Choose the repository, branch `main`, main file `app.py`.
3. Press **Deploy**. `requirements.txt` installs the Python packages, and `packages.txt` installs the browser and the fonts for the image export.

Uploaded data stay in the memory of the session. Only SPSS and R files pass through a temporary file, which is deleted after reading. Long bootstrap and Bayesian runs are faster on your own computer than on the free cloud.

## Data

One row for each unit and period. Formats: xlsx, xls, xlsm, xlsb, ods, csv, txt, tsv, dta, sav, parquet, json, rds, rdata. Missing values and units of different length are accepted by most models. A test that needs a balanced panel says so, and the page "Data" can balance it.

The five simulated examples in `sample_data` describe no real firm, country or market: firms (static and dynamic), growth (ARDL), emissions (quantile), macro (VAR) and daily returns (quantile GARCH).

## Pages

| Page | What it does | Stata and R commands with the same methods |
|---|---|---|
| **BEFORE THE MODEL** | | |
| **Look at the data** | | |
| Figures of every unit | One figure for each unit, all its variables together, and the relation with the regressors unit by unit | `xtline`, `twoway, by()` |
| All units together | Paths of all units with mean and median, spread over time, map of units and periods | `xtline, overlay`; R `panelView` |
| Within and between | Tables and figures of the within and the between variation, slopes in both views | `xtsum`, `xtreg, be`, `xtreg, fe` |
| Correlation matrices | Overall, between, within and in differences; unit by unit and period by period | `pwcorr`, `spearman` |
| Heterogeneity | Mean and median over units and over time, box plots, slopes, tests | `oneway`, `anova`, `kwallis`, `median`, `robvar`; R `plotmeans` |
| Distributions, gaps, outliers | Shapes, persistence, groups of units, dependence, missing and outlying values | `xtsum`, `xttab`, `xtline`, `xtpretest summary`, `pwcorr`, `xtcd2`; R `panelView`, `plotmeans` |
| **First checks** | | |
| Which family? | Runs the tests that separate the families and says where to go |  |
| Multicollinearity | VIF within units, condition indices, Farrar-Glauber, Theil | `xttestpanel vif`, `coldiag2`, `fgtest`, `theilr2` |
| Outliers and influence | Rows, units and pairs of units that drive the result | `xtinfluence`, `xtlvr2plot`, `xtoutliers`, `xtvsom`, `xtlossf` |
| **Panel tests** | | |
| Cross-section dependence | CD, CDw, CDw+, CD*, LM tests, the exponent of dependence, dependence at quantiles | `xtcd2`, `xtcse2`, `xtcsdq`, `xttestpanel csd` |
| Hsiao homogeneity test | Homogeneity of slopes and intercepts: F1, F2, F3 in sequence, robust versions, over units and over periods | `xtpretest, hsiao robust` |
| Slope homogeneity | Swamy, Delta, HAC and bootstrap versions, quantile slopes | `xthst`, `xtbhst`, `xtqsh` |
| Panel unit roots | LLC, IPS, Fisher, Breitung, Hadri, CIPS, PANIC, Moon-Perron and quantile tests | `xtunitroot`, `xtcips`, `xtcipsm`, `xtpanic`, `xtpqroot`, `xtmunitroot`, `xtmixedroot`, `xtboundpanico` |
| Unit roots: breaks, short panels | Breaks, Fourier terms, quantiles, fixed-T tests | `xtlmbreak`, `xturcoint`, `xtpkpss`, `xtfpanic` |
| Structural breaks | Breaks in the slopes at unknown dates, their number and intervals | `xtbreak`, `xtpretest breaks` |
| **STATIC AND DYNAMIC** | | |
| **Choose the model** | | |
| Which static or dynamic model? | Runs the pre-tests on your data and suggests a family |  |
| Pooled, fixed or random? | F and LM tests, Hausman, Mundlak, overidentification, robust versions, poolability, errors, functional form | `xtpretest`, `xttest0`, `xttest1`, `hausman`, `xtoverid`, `rhausman`, `xttestpanel hausman`, `estat mundlak`, `resetxt`; R plm `plmtest`, `pFtest`, `phtest`, `pooltest`, `piest` |
| **Static models** | | |
| Fixed, random, pooled | Nine estimators side by side, ten kinds of standard errors, wild bootstrap | `xtreg`, `reghdfe`, `xtscc`, `xthybrid`; R plm `plm`, `pggls` |
| Pooled regression | OLS on all rows with every regression diagnostic: pooling, variance, form, normality, stability | `regress` and its `estat` tests, `linktest`, `swilk`, `sktest` |
| Dummy variables (LSDV) | areg and regress with dummies, tests of the dummies, diagnostics, trends, bias correction | `areg`, `regress i.id`, `testparm`, `xtbcfe`, `xtlsdvc` |
| GLS, PCSE, Driscoll-Kraay, AR(1) | Feasible GLS, fixed effects GLS (pggls), panel-corrected errors, AR(1) models | `xtgls`, `xtpcse`, `xtregar`, `xtscc`; R plm `pggls`, `vcovSCC` |
| Regressors constant over time | Correlated random effects, Hausman-Taylor, FEF, FEVD | `xthtaylor`, `xtreg cre`, `estat mundlak`, `xthybrid`, `xtfef`, `xtfevd` |
| Random and unit-specific slopes | Swamy, mean group, correlated random coefficients, Hsiao | `xtrc`, `xtrchh2`, `xtfixedcoeftvcu`, `xtmg` |
| Fixed effects, individual slopes | FEIS: a trend or slope of its own for every unit, xtart and bootstrapped Hausman tests | `xtfeis`, `xtart`, `xtbsht`; R `feisr` |
| Jackknife, factors, Fama-MacBeth | Bias correction, interactive effects, period regressions | `xtspj`, `regife`, `xtfmb` |
| **Beyond a common slope** | | |
| Asymmetric fixed effects | Different effects of rises and falls | `xtasym` |
| Coefficients over time | Smooth slopes and trend with fixed effects | `xtnptimevar`; R `tvReg` |
| Breaks and outliers by indicators | FESIS, IIS, TIS, CFESIS and joint versions | `xtgets`; R `getspanel` |
| Robust estimation | M, S, MM and weighted likelihood | `xtrobreg`, `xtrobust`, `robreg` |
| Ridge, lasso, double selection | Collinear or many regressors, inference after selection | `xtregfem`, `xtregrem`, `xtregbem`, `lassopack`, `pdslasso`; R `hdm` |
| **Endogenous regressors** | | |
| Instrumental variables | 2SLS, LIML, GMM, CUE, control function, EC2SLS, weak-instrument tests | `xtivreg`, `xtivreg2`, `ivreghdfe`, `cfregress`, `dmexogxt`, `estat weakrobust`, `weakivtest` |
| Doubtful or missing instruments | Lewbel, kinky least squares, plausible exogeneity | `ivreg2h`, `kinkyreg`, `plausexog` |
| **Dynamic panels** | | |
| Dynamic panel GMM | Collapse, curtail, components, weak-instrument checks, every post-test | `xtabond2`, `xtdpdgmm`, `xtdpdgmmfe`, `xtdpdserial`, `xtdynestimb` |
| Bias correction and likelihood | LSDVC, bootstrap correction (Everaert-Pozzi 2007), bias-corrected moments, QML, SEM | `xtdpdbc`, `xtlsdvc`, `xtbcfe`, `xtdpdqml`, `xtdpdml` |
| Common factors, chosen instruments | Defactored IV, factor-proxy GMM, lasso-selected instruments | `xtivdfreg`, `xtgmmfa`, `xtabondlasso` |
| Anderson-Hsiao and Han-Phillips | Anderson-Hsiao (1982), Han-Phillips (2010), X-differencing, unit-specific dynamics | `xtfdls`, `xtxdiff`, `xtmiv`, `heterogmm` |
| Heterogeneous dynamics | Distribution of means, variances and persistence over the units | `phmoment`, `phkd`, `phecdf`; R `panelhetero` |
| Breaks and nonlinearity | Break at an unknown date, generalised spectral test | `xtdyntest break`, `xtdyntest lee` |
| **After the model** | | |
| Residual diagnostics | Effects, variance, serial correlation, dependence, normality, form: xttest0, xttest1, xttest2, xttest3, xttest4 | `xttestpanel`, `xttest0`, `xttest1`, `xttest2`, `xttest3`, `xttest4`, `resetxt`, `xtserial`, `xtcsd`, `xtistest`, `xtqptest`, `xthrtest` |
| Normality after random effects | Skewness and kurtosis of the unit effect and of the error, tested apart (xtsktest) | `xtsktest` |
| Robustness of a coefficient | Specification curve, leave one out, windows, groups, placebo, omitted variables | `psacalc`, `ritest`, `bootstrap`, `rolling`; R `specr`, `fwildclusterboot` |
| **PANEL ARDL** | | |
| **Choose the model** | | |
| Which ARDL model? | Runs the pre-tests on your data and suggests a branch of the family |  |
| Lag length of the ARDL | p and q for each unit by AIC or BIC | `ardl`, `xtpmg`, `xtpfardl` |
| **Cointegration** | | |
| Cointegration | Pedroni, Kao, Westerlund, Durbin-Hausman, CADF | `xtcointtest`, `xtpedroni`, `xtwest`, `xtcadfcoint`, `xtdhcoint` |
| Cointegration: breaks, factors | Structural breaks, common factors, nonlinear adjustment | `xtbreakcoint`, `xtcadfcoint`, `xtnonlincoint`, `xtmulticointgrat`, `xtccecoint`, `xtpcointegwe`, `xtpcointegboot` |
| Cointegration rank | Panel Johansen tests and the number of long-run relations | `xtpvarcoint`, `xtpb` |
| **Panel ARDL** | | |
| PMG, MG and DFE | Hausman test, multipliers, coefficients of every unit | `xtpmg`, `xtdcce2` (PMG by least squares) |
| Nonlinear ARDL | Increases and decreases, symmetry tests | `pnardl`, `xtcsnardl` |
| Fourier ARDL | Smooth breaks, linear or nonlinear | `xtpfardl`, `xtpfnardl` |
| Fourier mean group and SUR | Long-run equations with Fourier terms | `xtfmg` |
| SUR-ARDL and bounds tests | A system of ARDL equations, bootstrap bounds tests | `surardl` |
| Bias-corrected ARDL | Half-panel jackknife, analytical and bootstrap corrections, trimmed mean group | `xtbchpanel` |
| Long run in short panels | Bias corrections and Bayes estimators | `xtlongestim` |
| **ARDL with cross-section averages** | | |
| CS-ARDL, CS-DL, CS-ECM | Also CS-NARDL, Fourier CS-ARDL, dynamic CCE | `xtdcce2`, `xtcspqardl`, `xtcsnardl` |
| Choice of the averages | Rank condition, information criteria, regularised CCE | `xtdcce2` (rank condition, information criteria, regularised CCE) |
| CCE: I(1) factors, breaks | Common factors with unit roots, common break dates | `xtkpybreak` |
| Augmented mean group | Common dynamic process | `xtmg` |
| Newer CCE estimators | Dynamic pooled, generalised, selected averages | `xtdyncce`, `xtgcce`, `xtbestcce` |
| **Long run and dynamics** | | |
| Long-run estimators | Pooled Bewley, System PMG, Breitung, FMOLS, DOLS | `xtpb`, `xtpanelcoint`, `xtcointreg` |
| Polynomial long run | Squares and cubes, turning points | `xtpcmg` |
| Time-varying mean group | Coefficients that move over time | `xttvpivmg` |
| Responses to a shock | Mean group distributed lags | `xtpanelcoint mgdl` |
| **After the model** | | |
| Granger causality tests | Seven panel tests, every direction, by unit and by quantile | `xtgcause`, `xtfdh`, `xtgrangert`, `xtpgc`, `xtpcaus` |
| Diagnostics of the long run | Heteroskedasticity, serial correlation, form, collinearity, breaks | `xttestpanel`, `xtserial`, `xttest3` |
| **PANEL QUANTILE** | | |
| **Before the model, quantiles** | | |
| Do the data need quantiles? | All checks before a panel quantile model in one run, and what they suggest | `xtqrpretest`, `xtcsdq`, `xtqsh`, `xtpqroot` |
| Dependence at quantiles | Tests of no dependence at each quantile, links in the tails | `xtcsdq` |
| Slope homogeneity at quantiles | Swamy-type tests at each quantile, slope by slope and unit by unit | `xtqsh` |
| Unit roots at quantiles | Quantile CIPS, smooth breaks and Fourier terms, levels and differences | `xtpqroot` |
| Causality at quantiles | Both directions, rises and falls, panel bootstrap and unit by unit | `xtpcaus` |
| **Models with unit effects** | | |
| Quantiles via moments (MM-QR) | Location and scale functions, effects at every quantile that never cross, tests of the form | `xtqreg`, `mmqreg`, `mmqrtest`; R `MMQR` |
| Unit effects at every quantile | Unit dummies, modified jackknife, split-panel jackknife, smoothed estimator | `xtfeqiv` |
| Koenker (2004) and the lasso | Penalised unit effects common to all quantiles, adaptive lasso, choice of the penalty | R `rqpd`, `pqrfe`, `alqrfe` |
| Canay, correlated effects, pooled | Two-step estimator, Mundlak and Abrevaya-Dahl, pooled quantile regression | `qregfe`, `qreg`; R `rqpd` |
| Period effects, shocks | Unit and period effects with bias corrections, errors robust to common shocks | `xttwfeqr`, `xtpqcs` |
| Non-additive effects (Powell) | Unit effects inside the disturbance, instruments, MCMC | `qregpd` |
| Autoregressive errors | Errors that follow an autoregression at each quantile | `xtqregark` |
| Expectiles and M-quantiles | Asymmetric least squares and Huber loss with fixed effects | R `pqrfe` |
| Random effects and latent groups | Mixed quantile models, finite mixtures, hidden Markov states | R `lqmm`, `lqmix`, `qrLMM` |
| Minimum distance | Within, between, efficient, random-effects and Hausman-Taylor second steps | `mdqr`, `xtmdqr` |
| Unconditional quantiles (RIF) | Effects on the quantiles of the whole population | `xtrifreg` |
| All estimators side by side | Seventeen estimators of the same equation in one table and figure |  |
| **Endogeneity and dynamics** | | |
| Instrumental variables, quantiles | Inverse quantile regression, Harding-Lamarche, smoothed GMM | `xtfeqiv`, `xtpqgmm` |
| Dynamic panels, quantiles | Lagged outcome with instruments, jackknife, long-run effects | `xtpqgmm`, `xtfeqiv` |
| **Heterogeneity and factors** | | |
| Quantiles of the unit slopes | Distribution of the slopes over the units, two kinds of inference | `xtheteroquant` |
| Interactive effects and factors | Quantile factors with unit loadings, nuclear norm |  |
| **Long run and local projections** | | |
| Panel quantile ARDL | Long and short run at each quantile, MG, PMG, DFE, asymmetric versions | `xtpqardl` |
| Quantile CS-ARDL and CS-DL | Quantile ARDL with cross-section averages for dependent units | `xtcspqardl`, `xtpqcce` |
| Quantile CCE | Smoothed CCE mean group, two-step error correction | `xtpqcce`, `xtcspqardl` |
| Quantile local projections | Responses of the quantiles over horizons, states, joint tests, risk ahead |  |
| **Breaks, thresholds, groups** | | |
| Breaks over time, quantiles | Unknown number of breaks at each quantile, fused lasso, test of constancy | `xtquantilebreak` |
| Kinks | Slopes that bend at unknown points, number of kinks, common kink test | `xtptqr` |
| Thresholds | Two regimes with a threshold for each quantile | `xtptqr` |
| Latent groups of slopes | Units sorted into groups with the same slopes |  |
| **Quantile on quantile** | | |
| Quantile on quantile | Surface of effects over both quantiles, significance, checks | `xtqqr` |
| Quantile on quantile, KRLS | Machine learning version with pointwise marginal effects | `xtqqkrls` |
| **Systems, networks, risk, policy** | | |
| Lags of the quantile VAR | Information criterion over quantiles | `xtpqvar lagselect` |
| Panel quantile VAR | Quantile impulse responses, decompositions, stress tests, Granger tests | `xtpqvar` |
| Network quantile regression | Spillovers between units at each quantile, shocks through the network | `nqar`, `dnqr` |
| Quantile GARCH and VaR | Risk of many series, groups of coefficients, backtests | `xtpanelgarch` |
| Quantile treatment effects | Changes in changes, panel and copula methods, placebo periods | R `qte` |
| **PANEL VAR** | | |
| **Before the VAR** | | |
| Dependence in the VAR | CD and bias-adjusted LM tests, residual correlations | `xtpsvarcsd csd` |
| Lag length of the VAR | AIC, BIC, HQ and general-to-specific, unit by unit | `xtpsvarcsd lagsel` |
| Number of common factors | Six Bai and Ng criteria, factors and loadings | `xtpsvarcsd factors` |
| **Classical panel VAR** | | |
| GMM: lags and instruments | Model and moment selection criteria on a common sample | `xtvarsoc, pvarsoc` |
| GMM and fixed effects | Difference, orthogonal-deviation and system GMM, LSDV; tests, impulse responses, bootstrap bands | `xtvar, pvar, xtvar2` |
| Local projections | Fixed effects, split-panel jackknife, instruments, GMM; states, signs and interactions | `xtlp, locproj` |
| **Cointegration and structural panel VAR** | | |
| Lags, breaks and factors | One lag order and common break dates for the whole panel | `xtpvarcoint speci` |
| Cointegration rank of the VAR | Johansen, Saikkonen-Lütkepohl, Breitung, CAIN and PANIC tests | `xtpvarcoint pcoint, xtpvarcoint coint` |
| Panel VAR, VECM and SVAR | Six ways to identify the shocks, panel block bootstrap | `xtpvarcoint pvar, pvec, vecm, pid, irf, fevd, sboot` |
| **Panel VAR with common shocks** | | |
| Fully modified VAR with factors | Huang (2008) | `xtpsvarcsd fmvar` |
| Mean group and fixed effects | Rebucci (2010) | `xtpsvarcsd pool` |
| Common and idiosyncratic shocks | Pedroni (2013) | `xtpsvarcsd svar` |
| Proxy and recursive SVAR | Empting, Öztürk, Maxand and Wagner (2026) | `xtpsvarcsd proxy` |
| Granger causality, common factors | Nazlioglu and Karul (2024) | `xtpsvarcsd causality` |
| **Bayesian panel VAR** | | |
| Forecasting panel VAR | Hierarchical and grouped priors, conditional and bounded forecasts, out-of-sample evaluation | R `bpvars` |
| Hierarchical VAR with factors | Gilhooly, Weale and Wieladek (2012) | `xtpsvarcsd hbayes` |
| Restriction search (S4) | Koop and Korobilis (2016) | `xtpsvarcsd s4` |
| Multicountry index VAR | Canova and Ciccarelli (2009) | `xtpsvarcsd index` |
| Time-varying VAR for forecasting | Canova and Ciccarelli (2004) | `xtpsvarcsd tvp` |
| **Multilevel panel VAR** | | |
| Multilevel VAR | Random coefficients; networks over time, within the period and between units | R `mlVAR` |
| Random-intercept VAR | Exact maximum likelihood for short panels | R `psychonetrics` |

The page "Methods and references" explains how to choose inside each family and lists the papers to cite.

## Tables and figures for an article

Every table and every figure can leave the app in a form that suits an article. The bar **Save the results for your article** stands at the top of the results and again at the end of the page:

| Button | What you get |
|---|---|
| **Word** | All tables and figures in the order of the page, numbered, with captions and notes. Tables have three rules, wide ones stand on landscape pages, and Word can build the list of tables from the captions |
| **Excel** | One sheet for each table, with numbers that stay numbers, and one for each figure |
| **Figures** | A zip archive with PNG, TIFF, PDF or SVG files and a list of the captions |
| **LaTeX** | `booktabs` tables with captions, labels and notes |
| **Web page** | Everything in one file, with interactive figures |

**Options** sets the font, the text size, the width in centimetres and the resolution of the figures, the number of the first table and figure, and which items to leave out. **Save this table** and **Save this figure** stand under each table and figure and save it alone; for a figure, **Numbers** gives its points in Excel.

Image files need Google Chrome, Chromium or Microsoft Edge on the computer that runs the app.

## Worth knowing

- **The advice follows fixed rules,** which are shown on the page. Several families can suit the same data, and the question of the study comes first.
- **Results stay** when you move between pages, until you load another file.
- **Bootstrap and Bayesian results** depend on the random seed, which is an option on each page and is stored in the export.
- Small numerical differences from other programs are possible where the methods leave a choice, such as bandwidths, lag rules or the degrees of freedom.

## Tests of the code

`python tests/pages.py linear csardl mmqr vgmm` runs pages with the example of their family, and `python tests/pages.py "mmqr:eff=two"` changes an option. With the app running on port 8623, `python tests/shots.py FOLDER` takes pictures of the main pages, and `python tests/tabs.py FOLDER linear+files csardl` opens every tab of a page, reports tables that are cut off and saves the exports.
