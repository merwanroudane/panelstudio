"""The families and their pages: key, function, title, icon, address, description."""
from . import (ardl, ardlpost, ardlpre, classic, cs, dummies, dynamic, errnorm, explore, family, feisp, flexi, hetero, homog, hpvar, ivs, look, mlvar, post, pre, psvar, qardlp, qmodels as qm, qpages as qp, qpre,
               qvarp, robust, static, varcoint, vargmm, varlp)

# key, name, icon, description, groups of pages
FAMILIES = [
    ("before", "Before the model", "travel_explore", "For every family: figures of every unit and of all units, within and between, correlations, heterogeneity over units and time, dependence and unit roots.", [
      ("Look at the data", [
        ("lunits", look.page_units, "Figures of every unit", "grid_view", "every-unit", "One figure for each unit, all its variables together, and the relation with the regressors unit by unit"),
        ("lall", look.page_all, "All units together", "stacked_line_chart", "all-units", "Paths of all units with mean and median, spread over time, map of units and periods"),
        ("lwb", look.page_wb, "Within and between", "swap_vert", "within-between", "Tables and figures of the within and the between variation, slopes in both views"),
        ("lcorr", look.page_corr, "Correlation matrices", "grid_on", "correlations", "Overall, between, within and in differences; unit by unit and period by period"),
        ("lhet", look.page_het, "Heterogeneity", "scatter_plot", "heterogeneity", "Mean and median over units and over time, box plots, slopes, tests"),
        ("explore", explore.page_explore, "Distributions, gaps, outliers", "travel_explore", "explore", "Shapes, persistence, groups of units, dependence, missing and outlying values")]),
      ("First checks", [
        ("which", family.page_which, "Which family?", "alt_route", "family", "Runs the tests that separate the families and says where to go"),
        ("collin", pre.page_collin, "Multicollinearity", "join_inner", "collinearity", "VIF within units, condition indices, Farrar-Glauber, Theil"),
        ("outliers", pre.page_outliers, "Outliers and influence", "ads_click", "outliers", "Rows, units and pairs of units that drive the result")]),
      ("Panel tests", [
        ("csd", pre.page_csd, "Cross-section dependence", "hub", "dependence", "CD, CDw, CDw+, CD*, LM tests, the exponent of dependence, dependence at quantiles"),
        ("homog", homog.page_homog, "Hsiao homogeneity test", "balance", "hsiao", "Homogeneity of slopes and intercepts: F1, F2, F3 in sequence, robust versions, over units and over periods"),
        ("slopes", pre.page_slopes, "Slope homogeneity", "compare_arrows", "slopes", "Swamy, Delta, HAC and bootstrap versions, quantile slopes"),
        ("unitroot", pre.page_unitroot, "Panel unit roots", "trending_flat", "unitroots", "LLC, IPS, Fisher, Breitung, Hadri, CIPS, PANIC, Moon-Perron and quantile tests"),
        ("urbreak", pre.page_urbreak, "Unit roots: breaks, short panels", "broken_image", "unitrootbreaks", "Breaks, Fourier terms, quantiles, fixed-T tests"),
        ("breaks", robust.page_breaks, "Structural breaks", "content_cut", "breaks", "Breaks in the slopes at unknown dates, their number and intervals")]),
    ]),
    ("static", "Static and dynamic", "stacked_line_chart", "Fixed and random effects, instruments, asymmetry, robust and penalised estimation, GMM.", [
      ("Choose the model", [
        ("guide", pre.page_guide, "Which static or dynamic model?", "explore", "guide", "Runs the pre-tests on your data and suggests a family"),
        ("effects", pre.page_effects, "Pooled, fixed or random?", "rule", "effects", "F and LM tests, Hausman, Mundlak, overidentification, robust versions, poolability, errors, functional form")]),
      ("Static models", [
        ("linear", static.page_linear, "Fixed, random, pooled", "stacked_line_chart", "linear", "Nine estimators side by side, ten kinds of standard errors, wild bootstrap"),
        ("pooled", classic.page_pooled, "Pooled regression", "table_rows", "pooled", "OLS on all rows with every regression diagnostic: pooling, variance, form, normality, stability"),
        ("lsdv", dummies.page_lsdv, "Dummy variables (LSDV)", "splitscreen", "lsdv", "areg and regress with dummies, tests of the dummies, diagnostics, trends, bias correction"),
        ("errors", static.page_errors, "GLS, PCSE, Driscoll-Kraay, AR(1)", "tune", "errors", "Feasible GLS, fixed effects GLS (pggls), panel-corrected errors, AR(1) models"),
        ("invariant", static.page_invariant, "Regressors constant over time", "push_pin", "invariant", "Correlated random effects, Hausman-Taylor, FEF, FEVD"),
        ("random", static.page_random, "Random and unit-specific slopes", "scatter_plot", "randomcoefficients", "Swamy, mean group, correlated random coefficients, Hsiao"),
        ("feis", feisp.page_feis, "Fixed effects, individual slopes", "ssid_chart", "individualslopes", "FEIS: a trend or slope of its own for every unit, xtart and bootstrapped Hausman tests"),
        ("other", static.page_other, "Jackknife, factors, Fama-MacBeth", "content_cut", "jackknife", "Bias correction, interactive effects, period regressions")]),
      ("Beyond a common slope", [
        ("asym", flexi.page_asym, "Asymmetric fixed effects", "swap_vert", "asymmetric", "Different effects of rises and falls"),
        ("tv", flexi.page_tv, "Coefficients over time", "show_chart", "timevarying", "Smooth slopes and trend with fixed effects"),
        ("gets", flexi.page_gets, "Breaks and outliers by indicators", "troubleshoot", "indicators", "FESIS, IIS, TIS, CFESIS and joint versions"),
        ("robust", flexi.page_robust, "Robust estimation", "shield", "robust", "M, S, MM and weighted likelihood"),
        ("regul", flexi.page_regul, "Ridge, lasso, double selection", "filter_alt", "regularised", "Collinear or many regressors, inference after selection")]),
      ("Endogenous regressors", [
        ("iv", ivs.page_iv, "Instrumental variables", "swap_calls", "iv", "2SLS, LIML, GMM, CUE, control function, EC2SLS, weak-instrument tests"),
        ("noiv", ivs.page_noiv, "Doubtful or missing instruments", "help_center", "noinstruments", "Lewbel, kinky least squares, plausible exogeneity")]),
      ("Dynamic panels", [
        ("gmm", dynamic.page_gmm, "Dynamic panel GMM", "sync_alt", "gmm", "Collapse, curtail, components, weak-instrument checks, every post-test"),
        ("bias", dynamic.page_bias, "Bias correction and likelihood", "balance", "biascorrection", "LSDVC, bootstrap correction (Everaert-Pozzi 2007), bias-corrected moments, QML, SEM"),
        ("factor", dynamic.page_factor, "Common factors, chosen instruments", "device_hub", "factors", "Defactored IV, factor-proxy GMM, lasso-selected instruments"),
        ("simple", dynamic.page_simple, "Anderson-Hsiao and Han-Phillips", "call_split", "differencing", "Anderson-Hsiao (1982), Han-Phillips (2010), X-differencing, unit-specific dynamics"),
        ("hetdyn", hetero.page_hetdyn, "Heterogeneous dynamics", "insights", "heterogeneousdynamics", "Distribution of means, variances and persistence over the units"),
        ("dtests", dynamic.page_dtests, "Breaks and nonlinearity", "broken_image", "dynamictests", "Break at an unknown date, generalised spectral test")]),
      ("After the model", [
        ("diag", post.page_diag, "Residual diagnostics", "fact_check", "diagnostics", "Effects, variance, serial correlation, dependence, normality, form: xttest0, xttest1, xttest2, xttest3, xttest4"),
        ("ecnorm", errnorm.page_ecnorm, "Normality after random effects", "ssid_chart", "errornormality", "Skewness and kurtosis of the unit effect and of the error, tested apart (xtsktest)"),
        ("onecoef", robust.page_robust, "Robustness of a coefficient", "verified", "robustness", "Specification curve, leave one out, windows, groups, placebo, omitted variables")]),
    ]),
    ("ardl", "Panel ARDL", "timeline", "Long run and short run: cointegration, PMG, nonlinear, Fourier, SUR and CS-ARDL.", [
      ("Choose the model", [
        ("aguide", ardlpre.page_guide, "Which ARDL model?", "explore", "ardl-guide", "Runs the pre-tests on your data and suggests a branch of the family"),
        ("lags", ardlpre.page_lags, "Lag length of the ARDL", "straighten", "lags", "p and q for each unit by AIC or BIC")]),
      ("Cointegration", [
        ("coint", ardlpre.page_coint, "Cointegration", "link", "cointegration", "Pedroni, Kao, Westerlund, Durbin-Hausman, CADF"),
        ("cointb", ardlpre.page_cointb, "Cointegration: breaks, factors", "add_link", "cointegrationbreaks", "Structural breaks, common factors, nonlinear adjustment"),
        ("arank", ardlpre.page_rank, "Cointegration rank", "format_list_numbered", "rank", "Panel Johansen tests and the number of long-run relations")]),
      ("Panel ARDL", [
        ("ardl", ardl.page_ardl, "PMG, MG and DFE", "timeline", "pmg", "Hausman test, multipliers, coefficients of every unit"),
        ("nardl", ardl.page_nardl, "Nonlinear ARDL", "swap_vert", "nardl", "Increases and decreases, symmetry tests"),
        ("fardl", ardl.page_fardl, "Fourier ARDL", "ssid_chart", "fourier", "Smooth breaks, linear or nonlinear"),
        ("fmg", ardl.page_fmg, "Fourier mean group and SUR", "graphic_eq", "fouriermg", "Long-run equations with Fourier terms"),
        ("surardl", ardl.page_surardl, "SUR-ARDL and bounds tests", "account_tree", "surardl", "A system of ARDL equations, bootstrap bounds tests"),
        ("abias", ardl.page_bias, "Bias-corrected ARDL", "balance", "ardl-biascorrection", "Half-panel jackknife, analytical and bootstrap corrections, trimmed mean group"),
        ("longb", ardl.page_longb, "Long run in short panels", "hourglass_bottom", "shortpanels", "Bias corrections and Bayes estimators")]),
      ("ARDL with cross-section averages", [
        ("csardl", cs.page_csardl, "CS-ARDL, CS-DL, CS-ECM", "diversity_2", "csardl", "Also CS-NARDL, Fourier CS-ARDL, dynamic CCE"),
        ("averages", cs.page_averages, "Choice of the averages", "filter_list", "averages", "Rank condition, information criteria, regularised CCE"),
        ("cbreaks", cs.page_breaks, "CCE: I(1) factors, breaks", "call_split", "ccebreaks", "Common factors with unit roots, common break dates"),
        ("amg", cs.page_amg, "Augmented mean group", "trending_up", "amg", "Common dynamic process"),
        ("cce2", cs.page_cce2, "Newer CCE estimators", "auto_awesome", "newcce", "Dynamic pooled, generalised, selected averages")]),
      ("Long run and dynamics", [
        ("longrun", cs.page_longrun, "Long-run estimators", "anchor", "longrun", "Pooled Bewley, System PMG, Breitung, FMOLS, DOLS"),
        ("poly", cs.page_poly, "Polynomial long run", "moving", "polynomial", "Squares and cubes, turning points"),
        ("atv", cs.page_tv, "Time-varying mean group", "show_chart", "ardl-timevarying", "Coefficients that move over time"),
        ("mgdl", cs.page_mgdl, "Responses to a shock", "electric_bolt", "responses", "Mean group distributed lags")]),
      ("After the model", [
        ("cause", ardlpost.page_cause, "Granger causality tests", "conversion_path", "causality", "Seven panel tests, every direction, by unit and by quantile"),
        ("adiag", ardlpost.page_diag, "Diagnostics of the long run", "fact_check", "ardl-diagnostics", "Heteroskedasticity, serial correlation, form, collinearity, breaks")]),
    ]),
    ("quantile", "Panel quantile", "ssid_chart", "Effects over the whole distribution, with the unit roots, dependence and causality tests at quantiles.", [
      ("Before the model, quantiles", [
        ("need", qpre.page_need, "Do the data need quantiles?", "help_center", "checks", "All checks before a panel quantile model in one run, and what they suggest"),
        ("qcsd", qpre.page_csd, "Dependence at quantiles", "lan", "quantile-dependence", "Tests of no dependence at each quantile, links in the tails"),
        ("qhom", qpre.page_hom, "Slope homogeneity at quantiles", "compare_arrows", "homogeneity", "Swamy-type tests at each quantile, slope by slope and unit by unit"),
        ("qur", qpre.page_ur, "Unit roots at quantiles", "trending_flat", "unit-roots", "Quantile CIPS, smooth breaks and Fourier terms, levels and differences"),
        ("qcau", qpre.page_cause, "Causality at quantiles", "double_arrow", "quantile-causality", "Both directions, rises and falls, panel bootstrap and unit by unit")]),
      ("Models with unit effects", [
        ("mmqr", qm.page_mmqr, "Quantiles via moments (MM-QR)", "stacked_line_chart", "mmqr", "Location and scale functions, effects at every quantile that never cross, tests of the form"),
        ("qfe", qm.page_fe, "Unit effects at every quantile", "bar_chart", "unit-effects", "Unit dummies, modified jackknife, split-panel jackknife, smoothed estimator"),
        ("koen", qm.page_koenker, "Koenker (2004) and the lasso", "compress", "koenker", "Penalised unit effects common to all quantiles, adaptive lasso, choice of the penalty"),
        ("cana", qm.page_canay, "Canay, correlated effects, pooled", "layers", "canay", "Two-step estimator, Mundlak and Abrevaya-Dahl, pooled quantile regression"),
        ("shok", qm.page_shocks, "Period effects, shocks", "hub", "two-way", "Unit and period effects with bias corrections, errors robust to common shocks"),
        ("powl", qm.page_powell, "Non-additive effects (Powell)", "blur_on", "powell", "Unit effects inside the disturbance, instruments, MCMC"),
        ("qar", qm.page_ar, "Autoregressive errors", "timeline", "ar-errors", "Errors that follow an autoregression at each quantile"),
        ("expc", qm.page_expect, "Expectiles and M-quantiles", "show_chart", "expectiles", "Asymmetric least squares and Huber loss with fixed effects"),
        ("mixd", qm.page_mixed, "Random effects and latent groups", "scatter_plot", "mixed", "Mixed quantile models, finite mixtures, hidden Markov states"),
        ("mdqr", qm.page_md, "Minimum distance", "straighten", "minimum-distance", "Within, between, efficient, random-effects and Hausman-Taylor second steps"),
        ("rifq", qm.page_rif, "Unconditional quantiles (RIF)", "equalizer", "unconditional", "Effects on the quantiles of the whole population"),
        ("qall", qm.page_all, "All estimators side by side", "view_column", "compare", "Seventeen estimators of the same equation in one table and figure")]),
      ("Endogeneity and dynamics", [
        ("qiv", qm.page_iv, "Instrumental variables, quantiles", "swap_calls", "instruments", "Inverse quantile regression, Harding-Lamarche, smoothed GMM"),
        ("qdyn", qm.page_dyn, "Dynamic panels, quantiles", "sync_alt", "dynamic", "Lagged outcome with instruments, jackknife, long-run effects")]),
      ("Heterogeneity and factors", [
        ("hetq", qm.page_het, "Quantiles of the unit slopes", "groups", "unit-slopes", "Distribution of the slopes over the units, two kinds of inference"),
        ("qife", qm.page_ife, "Interactive effects and factors", "device_hub", "quantile-factors", "Quantile factors with unit loadings, nuclear norm")]),
      ("Long run and local projections", [
        ("qardl", qardlp.page_qardl, "Panel quantile ARDL", "stacked_line_chart", "pqardl", "Long and short run at each quantile, MG, PMG, DFE, asymmetric versions"),
        ("qcs", qardlp.page_qcs, "Quantile CS-ARDL and CS-DL", "hub", "cs-pqardl", "Quantile ARDL with cross-section averages for dependent units"),
        ("qcce", qardlp.page_qcce, "Quantile CCE", "water", "qcce", "Smoothed CCE mean group, two-step error correction"),
        ("qlp", qp.page_lp, "Quantile local projections", "ssid_chart", "local-projections", "Responses of the quantiles over horizons, states, joint tests, risk ahead")]),
      ("Breaks, thresholds, groups", [
        ("brkp", qp.page_brk, "Breaks over time, quantiles", "content_cut", "quantile-breaks", "Unknown number of breaks at each quantile, fused lasso, test of constancy"),
        ("kinkp", qp.page_kink, "Kinks", "show_chart", "kinks", "Slopes that bend at unknown points, number of kinks, common kink test"),
        ("jumpp", qp.page_jump, "Thresholds", "stairs", "thresholds", "Two regimes with a threshold for each quantile"),
        ("grpq", qp.page_grp, "Latent groups of slopes", "workspaces", "groups", "Units sorted into groups with the same slopes")]),
      ("Quantile on quantile", [
        ("qqp", qp.page_qq, "Quantile on quantile", "grid_on", "qq", "Surface of effects over both quantiles, significance, checks"),
        ("krlsp", qp.page_krls, "Quantile on quantile, KRLS", "blur_circular", "qq-krls", "Machine learning version with pointwise marginal effects")]),
      ("Systems, networks, risk, policy", [
        ("qlag", qvarp.page_qlag, "Lags of the quantile VAR", "straighten", "qvar-lags", "Information criterion over quantiles"),
        ("qvar", qvarp.page_qvar, "Panel quantile VAR", "account_tree", "qvar", "Quantile impulse responses, decompositions, stress tests, Granger tests"),
        ("netp", qp.page_net, "Network quantile regression", "share", "network", "Spillovers between units at each quantile, shocks through the network"),
        ("garq", qp.page_garch, "Quantile GARCH and VaR", "query_stats", "qgarch", "Risk of many series, groups of coefficients, backtests"),
        ("qtep", qp.page_qte, "Quantile treatment effects", "science", "qte", "Changes in changes, panel and copula methods, placebo periods")]),
    ]),
    ("var", "Panel VAR", "account_tree", "Systems of variables: GMM, cointegration, structural shocks, Bayesian, multilevel models and local projections.", [
      ("Before the VAR", [
        ("vcsd", psvar.page_csd, "Dependence in the VAR", "hub", "var-dependence", "CD and bias-adjusted LM tests, residual correlations"),
        ("lagsel", psvar.page_lagsel, "Lag length of the VAR", "straighten", "var-lags", "AIC, BIC, HQ and general-to-specific, unit by unit"),
        ("vfactors", psvar.page_factors, "Number of common factors", "scatter_plot", "var-factors", "Six Bai and Ng criteria, factors and loadings")]),
      ("Classical panel VAR", [
        ("gmmsel", vargmm.page_gmmsel, "GMM: lags and instruments", "rule", "gmmlags", "Model and moment selection criteria on a common sample"),
        ("vgmm", vargmm.page_gmm, "GMM and fixed effects", "groups", "var-gmm", "Difference, orthogonal-deviation and system GMM, LSDV; tests, impulse responses, bootstrap bands"),
        ("vlp", varlp.page_lp, "Local projections", "moving", "projections", "Fixed effects, split-panel jackknife, instruments, GMM; states, signs and interactions")]),
      ("Cointegration and structural panel VAR", [
        ("pspec", varcoint.page_pspec, "Lags, breaks and factors", "straighten", "speclags", "One lag order and common break dates for the whole panel"),
        ("vrank", varcoint.page_rank, "Cointegration rank of the VAR", "link", "var-rank", "Johansen, Saikkonen-Lütkepohl, Breitung, CAIN and PANIC tests"),
        ("pvec", varcoint.page_pvec, "Panel VAR, VECM and SVAR", "device_hub", "pvec", "Six ways to identify the shocks, panel block bootstrap")]),
      ("Panel VAR with common shocks", [
        ("fmvar", psvar.page_fmvar, "Fully modified VAR with factors", "account_tree", "fmvar", "Huang (2008)"),
        ("vpool", psvar.page_pool, "Mean group and fixed effects", "compare_arrows", "pool", "Rebucci (2010)"),
        ("vsvar", psvar.page_svar, "Common and idiosyncratic shocks", "call_split", "svar", "Pedroni (2013)"),
        ("proxy", psvar.page_proxy, "Proxy and recursive SVAR", "gps_fixed", "proxy", "Empting, Öztürk, Maxand and Wagner (2026)"),
        ("vcause", psvar.page_causality, "Granger causality, common factors", "conversion_path", "var-causality", "Nazlioglu and Karul (2024)")]),
      ("Bayesian panel VAR", [
        ("hpvar", hpvar.page_hpvar, "Forecasting panel VAR", "online_prediction", "forecasting", "Hierarchical and grouped priors, conditional and bounded forecasts, out-of-sample evaluation"),
        ("hbayes", psvar.page_hbayes, "Hierarchical VAR with factors", "stacks", "hierarchical", "Gilhooly, Weale and Wieladek (2012)"),
        ("s4", psvar.page_s4, "Restriction search (S4)", "manage_search", "restrictions", "Koop and Korobilis (2016)"),
        ("vindex", psvar.page_index, "Multicountry index VAR", "stacked_line_chart", "index", "Canova and Ciccarelli (2009)"),
        ("vtvp", psvar.page_tvp, "Time-varying VAR for forecasting", "timeline", "var-timevarying", "Canova and Ciccarelli (2004)")]),
      ("Multilevel panel VAR", [
        ("mlvar", mlvar.page_mlvar, "Multilevel VAR", "diversity_3", "multilevel", "Random coefficients; networks over time, within the period and between units"),
        ("ripvar", mlvar.page_ripvar, "Random-intercept VAR", "groups_3", "randomintercept", "Exact maximum likelihood for short panels")]),
    ]),
]
GROUPS = [(g, m) for *_, G in FAMILIES for g, m in G]
FAMILY = {k: f for f, *_, G in FAMILIES for _, m in G for k, *_ in m}
