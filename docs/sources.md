# Sources

All citations for the pipeline, organized by topic. Each entry says in one line why it is
here. Add to this file rather than to the README or the math notes.

## Data sources (the free APIs the data layer reads)

- U.S. Securities and Exchange Commission. *EDGAR Application Programming Interfaces* —
  `https://www.sec.gov/search-filings/edgar-application-programming-interfaces`. The four
  keyless endpoints `pipeline/data/fundamentals.py` reads: `files/company_tickers.json` and
  `include/ticker.txt` (both current ticker -> CIK, and both incomplete about *different*
  companies — measured on 2026-09-20 over the S&P 500 superset, the JSON resolved 646 of 1005 and
  the tab-separated file 692, their union 721; the JSON alone was missing seven current index
  members, so the module merges them. A renamed or delisted symbol is in neither, which is why a
  historical constituent can resolve to nothing),
  `data.sec.gov/api/xbrl/companyfacts/CIK##########.json` (every XBRL fact a filer has ever
  reported, each carrying both the period `end` and the `filed` date — the pipeline keys on
  `filed`), and `data.sec.gov/submissions/CIK##########.json` (filer metadata, including the SIC
  code). The access policy asks for a contact `User-Agent` and publishes a 10 requests/second
  limit; both are honoured (`SEC_USER_AGENT`, `fundamentals.MIN_INTERVAL`). The submissions
  document is also read for *identity*, not only the SIC code: its `formerNames` entries (each
  with a `from` and a `to`) and its filing-date coverage (`filings.recent.filingDate` plus the
  `filingFrom`/`filingTo` of the older `filings.files` pages) are what
  `fundamentals.resolve_identity` uses to decide whether the filer holding a ticker *today* can
  have been the company that held it during a past index-membership window. Both ticker files are
  current listings only and carry no history, so this is the only dated identity evidence EDGAR
  offers without a full-text filing search.
- U.S. Securities and Exchange Commission. *Standard Industrial Classification (SIC) Code List* —
  `https://www.sec.gov/search-filings/standard-industrial-classification-sic-code-list`. The
  taxonomy behind `fundamentals.SIC_SECTOR_RANGES`, which maps the four-digit code to one of the
  eleven GICS sectors as a coarse fallback for names in the `Unknown` sector bucket. SIC is a 1987
  classification of what a company makes and GICS is a classification of where its revenue comes
  from; the two disagree structurally (SIC has neither Communication Services nor Real Estate),
  which is why the mapping is a fallback and not a substitute. Two ranges are deliberately split
  against the SIC grouping to follow GICS: 5160 (wholesale chemicals, where Ashland files) goes to
  Materials rather than to Consumer Staples with the rest of the 5100s, and 6324 (hospital and
  medical service plans — the managed-care insurers) goes to Health Care rather than to Financials
  with the rest of the 6000s. Communications *equipment* (3661–3699, including 3663 broadcast and
  communications equipment) stays in Information Technology, which is where GICS puts hardware
  makers; Communication Services is the carriers and the media (4800–4899, 7800–7999).
- Federal Reserve Bank of St. Louis. *FRED API* — `https://fred.stlouisfed.org/docs/api/fred/`.
  The macro panel (`pipeline/data/macro.py`). Needs a free key (`FRED_API_KEY`).

## Risk-forecast evaluation (what `pipeline/risk_diagnostics.py` computes)

- Mincer, J. and Zarnowitz, V. (1969). "The Evaluation of Economic Forecasts." In *Economic
  Forecasts and Expectations*, NBER. The MZ regression: realized on forecast, slope 1 and
  intercept 0 for a good forecast.
- Andersen, T. G. and Bollerslev, T. (1998). "Answering the Skeptics: Yes, Standard Volatility
  Models Do Provide Accurate Forecasts." *International Economic Review* 39(4). Why an MZ
  regression on squared returns has low R^2 even for a correct model.
- Patton, A. J. (2011). "Volatility Forecast Comparison Using Imperfect Volatility Proxies."
  *Journal of Econometrics* 160(1). With a noisy realized-variance proxy only MSE and QLIKE rank
  models consistently. Start here. QLIKE is now computed: `risk_diagnostics.qlike` is
  `mean(x - log x - 1)` with `x = realized^2 / predicted`, and it is the `QLIKE` column of
  `risk_metrics.parquet` for every strategy.
- Patton, A. J. and Sheppard, K. (2009). "Evaluating Volatility and Correlation Forecasts." In
  *Handbook of Financial Time Series*, Springer. Survey; extends the tools to covariance
  matrices.
- Hansen, P. R. and Lunde, A. (2005). "A Forecast Comparison of Volatility Models: Does Anything
  Beat a GARCH(1,1)?" *Journal of Applied Econometrics* 20(7). Model comparison done properly.

## Alpha-signal evaluation (what `pipeline/alpha_diagnostics.py` computes)

- Grinold, R. C. and Kahn, R. N. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
  The fundamental law of active management, `IR = IC * sqrt(BR)`: the information coefficient is
  the correlation between forecast and realized active returns, breadth the number of independent
  bets a year. `alpha_diagnostics.grinold_kahn` reports it under two breadth assumptions, because
  for a factor-timing signal the textbook count (active names x rebalances) is not the number of
  independent forecasts the model actually makes — ten PCA factors are.
- Clarke, R., de Silva, H. and Thorley, S. (2002). "Portfolio Constraints and the Fundamental
  Law of Active Management." *Financial Analysts Journal* 58(5). The transfer coefficient, which
  extends the law to `IR = IC * sqrt(BR) * TC`: the cross-sectional correlation between
  risk-adjusted forecasts `mu_i / sigma_i` and risk-adjusted active weights `w_i sigma_i`, equal
  to 1 for the unconstrained mean-variance book and falling as constraints bind. This is
  `alpha_diagnostics.tc_series`, the implementation half of the signal-vs-implementation
  diagnosis.
- Mincer, J. and Zarnowitz, V. (1969) — as above, applied here to the *factor* forecast rather
  than to a variance: realized factor return on forecast factor return, slope 1 for a forecast
  that is scaled right.
- Newey, W. K. and West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix." *Econometrica* 55(3). The Bartlett-weighted
  long-run variance behind the IC's t-statistic (`alpha_diagnostics.newey_west_se`); a filtered
  signal's IC is positively autocorrelated, so the ordinary standard error of its mean is too
  small.
- Politis, D. N. and Romano, J. P. (1992). "A Circular Block-Resampling Procedure for Stationary
  Data." In *Exploring the Limits of the Bootstrap*, Wiley. The circular block bootstrap behind
  the factor-accuracy standard errors: whole rebalance rows resampled in blocks that wrap around
  the end of the sample, so the factors keep their contemporaneous correlation and the serial
  dependence inside a block survives. It also carries the standard error of
  `premium_accuracy`'s pooled cross-factor correlation.
- Dunn, O. J. (1961). "Multiple Comparisons Among Means." *Journal of the American Statistical
  Association* 56(293). The Bonferroni correction as a testing rule: test each of `n` hypotheses
  at `alpha / n` and the chance of any false rejection is at most `alpha`, under any dependence
  between the tests. `alpha_diagnostics.multiple_comparison_bar`, which puts the VIX tilt's bar at
  t 2.77 because it was the best of nine Stage B signals (`specs/alpha_vix_tilt.yaml`).
- Šidák, Z. (1967). "Rectangular Confidence Regions for the Means of Multivariate Normal
  Distributions." *Journal of the American Statistical Association* 62(318). The alternative,
  `1 - (1 - alpha)^(1/n)` per test: exact for independent tests, valid under positive
  dependence, and at `n = 9` a t of 2.766 against Bonferroni's 2.773. Not used, because the nine
  signals are variants of one estimator and Bonferroni needs no assumption about how they
  depend on each other.
- Harvey, C. R., Liu, Y. and Zhu, H. (2016). "... and the Cross-Section of Expected Returns."
  *Review of Financial Studies* 29(1). The argument that a factor found by searching needs a
  higher t than 2 — they propose about 3 for new factors — and the reason a signal chosen from a
  grid is re-tested on data the grid never saw rather than argued for on the grid's own sample.
- No citation, but worth stating: `alpha_diagnostics.premium_accuracy` exists because the
  Grinold-Kahn and Mincer-Zarnowitz machinery above all scores a *timing* forecast, and a forecast
  built from a shrunk long-run premium does not move through time. Its per-factor comparison of
  forecast and realized *levels*, and its pooled correlation across factors, are the same questions
  asked of a quantity that is constant by design.

## Practitioner risk-model testing (bias statistic, regime adjustment, specific risk)

- Menchero, J., Orr, D. J. and Wang, J. (2011). "The Barra US Equity Model (USE4): Methodology
  Notes." MSCI. Bias statistics with confidence bands (about 1 +/- sqrt(2/T)), the volatility
  regime adjustment (`calibration: vra`), Bayesian shrinkage of specific risk
  (`idiosyncratic: {shrink: group}` — the weight `v = 1/(1 + q |sigma - sigma_bar|/Delta)` on a
  stock's own estimate, over sector x volatility groups), and the factor list the characteristic
  model follows. Also the **timing convention of the cross-sectional regression**: exposures are
  standardized and assigned as of the end of one period and the factor returns are estimated by
  regressing the *next* period's excess returns on them, so no return enters its own regressor.
  That is what `factor_model.exposure_timing: lagged` implements, and what the pipeline's original
  `contemporaneous` fit did not do — `reversal` is a trailing four-week return including week t,
  so regressing week t on it produced a factor return of +1.44% a week at t = 56 and a residual
  panel 32% too small. The same convention goes back to the two-pass procedure of Fama and MacBeth
  (below), where the first-pass betas are estimated on a window strictly before the cross-section
  they price.
- MSCI Barra (2007). *Barra Risk Model Handbook*. Origin of the bias statistic and of the
  factor-model testing chapter.
- Fama, E. F. and MacBeth, J. D. (1973). "Risk, Return, and Equilibrium: Empirical Tests."
  *Journal of Political Economy* 81(3). The two-pass cross-sectional procedure every model in this
  family descends from, and the origin of the timing convention above: the exposures a period's
  cross-sectional regression is run on are estimated on data strictly *before* that period, which
  is the point of the two passes. `factor_model.exposure_timing`.
- Connor, G., Goldberg, L. R. and Korajczyk, R. A. (2010). *Portfolio Risk Analysis*. Princeton
  University Press. Textbook treatment of factor-model estimation and risk-model evaluation,
  including the optimization bias of minimum-variance portfolios.

## Optimized portfolios and estimation error

- Jagannathan, R. and Ma, T. (2003). "Risk Reduction in Large Portfolios: Why Imposing the Wrong
  Constraints Helps." *Journal of Finance* 58(4). Constraints as implicit shrinkage; why
  constrained minimum variance beats unconstrained out of sample.
- Goldberg, L. R., Papanicolaou, A. and Shkolnik, A. (2022). "The Dispersion Bias." *SIAM
  Journal on Financial Mathematics* 13(2). Minimum-variance portfolios on PCA factor models are
  under-forecast because of dispersion error in the leading eigenvector. Their asymptotic regime
  is the relevant one here — N large against a *fixed* T, ours being N ~ 660 against T = 104 — and
  in it the estimated leading direction is the true one plus isotropic noise, so it is
  systematically more dispersed than the truth. The misalignment is
  `sin^2(theta) = N l^2 / (T lambda_1 + N l^2)` with `l^2` the level of the bulk the spike sits
  on; the same asymptotics inflate a *sample* leading eigenvalue by `N l^2 / T`, which is why
  `T lambda_1 + N l^2 = T lambda_hat_1`.
- Goldberg, L. R. and Kercheval, A. N. (2023). "James-Stein for the Leading Eigenvector."
  *PNAS* 120(2). The James-Stein rule that corrects it: shrink the leading eigenvector toward the
  constant vector `z = 1_N/sqrt(N)` by `c = max(0, 1 - nu^2 / var_cs(q_1))` with
  `nu^2 = sin^2(theta)/N` the noise's share of a component's cross-sectional variance —
  equivalently `c = max(0, 1 - sin^2(theta) / (1 - <q_1,z>^2))`, "give up the share of the
  vector's off-`z` dispersion that isotropic noise alone accounts for". Implemented on the
  k-frame's leading direction as `covariance.frame.shrink: jse_pc1`
  (`pipeline/estimation/frame.py::_jse_pc1`, which carries the derivation), where `l^2` comes from
  D: in a factor model the trailing spectrum *is* the specific block. GPS's bulk is isotropic, so
  they never have to say *which* summary of it; ours is a per-name GARCH forecast, and the level
  used is the corrected direction's own, `l^2 = q_1' D q_1`, with the flat `mean(D)` kept as the
  literal-GPS fallback (both recorded). The James-Stein
  algebra itself — `jse_shrink_eigenvector` — lives in `pipeline/estimation/shrinkage.py`, and
  the PCA factor model applies the same rule to its own PC1 under
  `covariance.factor_model.jse_pc1`.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). "Optimal Versus Naive Diversification: How
  Inefficient is the 1/N Portfolio Strategy?" *Review of Financial Studies* 22(5). The
  equal-weight benchmark.
- Garlappi, L., Uppal, R. and Wang, T. (2007). "Portfolio Selection with Parameter and Model
  Uncertainty." *Review of Financial Studies* 20(1).

## Factor models and covariance estimation

- Connor, G. and Korajczyk, R. A. (1986). "Performance Measurement with the Arbitrage Pricing
  Theory: A New Framework for Analysis." *Journal of Financial Economics* 15(3). Asymptotic PCA
  for factor extraction.
- Bai, J. and Ng, S. (2002). "Determining the Number of Factors in Approximate Factor Models."
  *Econometrica* 70(1). Factor-count selection.
- Fan, J., Fan, Y. and Lv, J. (2008). "High Dimensional Covariance Matrix Estimation Using a
  Factor Model." *Journal of Econometrics* 147(1).
- Fan, J., Liao, Y. and Mincheva, M. (2013). "Large Covariance Estimation by Thresholding
  Principal Orthogonal Complements." *JRSS-B* 75(4). POET (`residual: poet`).
- Ledoit, O. and Wolf, M. (2004). "A Well-Conditioned Estimator for Large-Dimensional Covariance
  Matrices." *Journal of Multivariate Analysis* 88(2). Linear shrinkage (`ledoit_wolf`, scored
  and removed 2026-09-25; see `docs/decisions.md`).
- Ledoit, O. and Wolf, M. (2020). "Analytical Nonlinear Shrinkage of Large-Dimensional
  Covariance Matrices." *Annals of Statistics* 48(5). Nonlinear eigenvalue shrinkage
  (`factor_cov.eig_shrink: nonlinear`, `shrinkage.nonlinear_eigenvalue_shrinkage`): keep the sample
  eigenvectors and replace each sample eigenvalue by the Ledoit-Peche oracle value
  `d_i = lam_i / [(pi q lam_i f(lam_i))^2 + (1 - q - pi q lam_i Hf(lam_i))^2]`, with `f` the density
  of the limiting sample spectral distribution and `Hf` its Hilbert transform. The contribution of
  this paper over their earlier QuEST procedure is that both can be estimated straight off the
  sample eigenvalues with a kernel instead of by numerically inverting Marchenko-Pastur: bandwidth
  `h = n^(-1/3)` scaled per eigenvalue (`h_j = h lam_j`), an Epanechnikov kernel, and its Hilbert
  transform in closed form — which is why it is that kernel and not a Gaussian. Applied here to the
  named block's sub-spectrum `lam_2 .. lam_K` at `q = (K-1)/(T-1)`, the leading eigenvalue being
  kept as the sample value; see `pipeline/estimation/factor_cov.py::shrink_block_eigenvalues` for
  why the spike is removed first and why the asymptotics are rough at K = 18. The same routine is
  applied to the spectrum of the block's *correlation* matrix by `factor_cov.corr_eig_shrink`
  (`shrink_block_correlation_eigenvalues`, an instrument and off by default): the paper is
  scale-equivariant and says nothing about which matrix its argument is, so the only extra step is
  putting the shrunk `R` back on the unit diagonal — the oracle is a statement about each
  eigenvalue separately and does not preserve the diagonal.
- Marchenko, V. A. and Pastur, L. A. (1967). "Distribution of Eigenvalues for Some Sets of Random
  Matrices." *Matematicheskii Sbornik* 72(4). The noise eigenvalue edge
  `sigma^2 (1 + sqrt(N/T))^2` that `covariance.frame.rank: mp` keeps directions above
  (`pipeline/estimation/frame.py`).
- Baik, J., Ben Arous, G. and Peche, S. (2005). "Phase Transition of the Largest Eigenvalue for
  Non-null Complex Sample Covariance Matrices." *Annals of Probability* 33(5). The spiked
  covariance model behind `factor_model.pca_variance: debiased`
  (`factor_models.spiked_oos_variance`): a population spike `ell` (in units of the noise level)
  is invisible below `1 + sqrt(gamma)` with `gamma = N/df`, and above it the *sample* eigenvalue
  converges to `ell (1 + gamma/(ell - 1))` — the relation that is inverted there to recover
  `ell` from the sample eigenvalue.
- Paul, D. (2007). "Asymptotics of Sample Eigenstructure for a Large Dimensional Spiked
  Covariance Model." *Statistica Sinica* 17(4). The companion result used in the same place: the
  squared overlap between the sample and population eigenvectors,
  `cos^2 = (1 - gamma/(ell-1)^2) / (1 + gamma/(ell-1))`, which is what makes the out-of-sample
  variance of a *sample* direction `sigma^2 (1 + (ell - 1) cos^2)` rather than the population
  eigenvalue `sigma^2 ell`.
- Donoho, D., Gavish, M. and Johnstone, I. (2018). "Optimal Shrinkage of Eigenvalues in the
  Spiked Covariance Model." *Annals of Statistics* 46(4). Optimal nonlinear shrinkers built from
  exactly those two relations, by loss function. Checked against `spiked_oos_variance` on
  2026-09-20 and found to be the *same* estimator for the loss that matters here: their Frobenius
  shrinker for `Sigma` is `eta = 1 + (ell - 1) cos^2` in noise units, which is (3) there term for
  term. In particular it does not rescue a direction below the phase transition — every loss they
  treat sends `cos^2` to 0 there — which is what the measured sub-threshold floor
  (`factor_models.SUBTHRESHOLD_EXCESS_FLOOR`) is for.
- Engle, R. (2002). "Dynamic Conditional Correlation: A Simple Class of Multivariate GARCH
  Models." *Journal of Business and Economic Statistics* 20(3). `factor_cov: dcc` (scored and
  removed 2026-09-25; see `docs/decisions.md`).
- Hamilton, J. D. (1989). "A New Approach to the Economic Analysis of Nonstationary Time Series
  and the Business Cycle." *Econometrica* 57(2). The regime-switching framing behind the
  regime layer (`factor_cov.regime_method`, scored and removed 2026-09-25; see
  `docs/decisions.md`): a small number of discrete states,
  each with its own second moments, and a persistent state process. Two deliberate departures.
  The state here is **observed, not filtered** — it is a hysteresis threshold on the VIX ratio
  rather than a latent Markov chain whose transition matrix and smoothed probabilities are
  estimated jointly with the variances — because the whole sample holds about 25 stress episodes
  and a two-state Markov switching model fitted on 18 factor series from that would be estimating
  more than the data supports; the dead band is the cheap stand-in for the persistence a
  transition matrix would supply. And only the **variances** switch: the correlations are pooled
  across states and shrunk, on the measurement that the correlation error is a level error in
  every VIX bucket. `regime_method: vix_soft` replaces the hard state with a logistic weight,
  which is the smooth-transition (STAR) reading of the same object.
- J.P. Morgan / Reuters (1996). *RiskMetrics — Technical Document*, 4th edition. The
  exponentially weighted covariance and the decay convention behind it: the weight on an
  observation `k` periods old is `lambda^k`, which is the `half_life` parametrisation
  `w_t = 0.5 ** ((T - 1 - t) / half_life)` used by `vix`'s `half_life` base (and, until they were
  removed, by `factor_cov: ewma` / `ogarch` / `dcc`) in `pipeline/estimation/factor_cov.py`.
  RiskMetrics' own `lambda = 0.94`
  daily is a half-life of about 11 days; the weekly half-lives swept in
  `specs/archive/timing_compare.yaml` are the same idea at the frequency `F` lives on.
- Harvey, A., Ruiz, E. and Shephard, N. (1994). "Multivariate Stochastic Variance Models."
  *Review of Economic Studies* 61(2). **Recorded next step.** A state-space filter on `F`: log
  factor variances as a latent multivariate AR(1) observed through `log f_kt^2`, estimated by
  quasi-maximum likelihood with the Kalman filter. It is the principled version of what
  the removed `ewma`/`ogarch` did by hand — one persistence parameter per factor, estimated rather than chosen,
  and a common volatility factor across the block if the data asks for one. This is the follow-up
  to take up if the timing gains measured by `specs/archive/timing_compare.yaml` look worth the extra
  machinery, and only then: it is a materially larger estimator than a half-life.

## GARCH

- Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity." *Journal
  of Econometrics* 31(3). GARCH(p, q).
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). "On the Relation between the
  Expected Value and the Volatility of the Nominal Excess Return on Stocks." *Journal of
  Finance* 48(5). GJR-GARCH with the leverage term (`o: 1`).

## Return estimation and filtering

- Black, F. and Litterman, R. (1992). "Global Portfolio Optimization." *Financial Analysts
  Journal* 48(5). Equilibrium prior (`returns: bl`).
- Roth, M., Ozkan, E. and Gustafsson, F. (2013). "A Student's t Filter for Heavy Tailed Process
  and Measurement Noise." *ICASSP*. The robust Kalman update.
- Agamennoni, G., Nieto, J. I. and Nebot, E. M. (2012). "Approximate Inference in State-Space
  Models with Heavy-Tailed Noise." *IEEE Transactions on Signal Processing* 60(10).

### Shrinking a mean (`returns: factor_premia`)

- James, W. and Stein, C. (1961). "Estimation with Quadratic Loss." *Proceedings of the Fourth
  Berkeley Symposium* 1. The result the whole construction rests on: for three or more means,
  the vector of sample means is inadmissible, and shrinking them toward a common point strictly
  dominates it. A factor premium is exactly this problem — dozens of means, each measured with a
  standard error the size of the mean itself.
- Jorion, P. (1986). "Bayes-Stein Estimation for Portfolio Analysis." *Journal of Financial and
  Quantitative Analysis* 21(3). The same idea applied to expected returns for a portfolio, with
  the normal-normal posterior weight `w = tau^2 / (tau^2 + se^2)` that
  `factor_premia.shrink_premium` computes. Jorion shrinks toward the minimum-variance portfolio's
  mean and estimates `tau` from the data; Stage A shrinks toward a per-group prior and sets `tau`
  from the spec, which keeps the prior an explicit, auditable statement rather than one the sample
  chose. The empirical-Bayes variant (`tau^2` estimated per group as
  `max(0, mean_k (m_k - pi0_k)^2 - mean_k se_k^2)`) is the natural next switch.

### Conditioning a premium on a state (`returns: conditional_premia`)

- Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal
  Problems." *Technometrics* 12(1). The deviation model's estimator. Stage B quotes the penalty in
  years of prior evidence (`lam * 52` pseudo-weeks against `Z'Z ~ T I`), which is the ridge read as
  the normal-normal posterior with prior SD `sigma_e / sqrt(52 lam)` on each coefficient.
- Cooper, M. J., Gutierrez, R. C. and Hameed, A. (2004). "Market States and Momentum." *Journal of
  Finance* 59(3). Momentum profits depend on the market's prior state — the kind of state-dependent
  premium `conditioning: regime` is built to detect.
- Daniel, K. and Moskowitz, T. J. (2016). "Momentum Crashes." *Journal of Financial Economics*
  122(2). Momentum's payoff is forecastable from bear-market and high-volatility states; the
  motivation for putting the VIX ratio in `z`. (Not reproduced here: the style `beta`s on
  `vix_ratio` are of the order of one standard error.)

### The style priors (`prior: literature`)

Signs and rough magnitudes for `factor_premia.DEFAULT_LITERATURE_PRIORS`, annualised per one
standard deviation of exposure. They are priors, not estimates: the point of `prior: zero` being
the default is that the data here is allowed to disagree with all of them.

- Jegadeesh, N. and Titman, S. (1993). "Returns to Buying Winners and Selling Losers." *Journal of
  Finance* 48(1). Twelve-month momentum skipping the last month — the definition
  `characteristics.py` uses — positive. `momentum: +0.03`.
- Jegadeesh, N. (1990). "Evidence of Predictable Behavior of Security Returns." *Journal of
  Finance* 45(3). Short-horizon reversal, negative. `reversal: -0.02`; the exposure is a four-week
  cumulative return, which is also why a thirteen-week horizon cannot claim thirteen weeks of it.
- Ang, A., Hodrick, R. J., Xing, Y. and Zhang, X. (2006). "The Cross-Section of Volatility and
  Expected Returns." *Journal of Finance* 61(1). The low-volatility anomaly: high idiosyncratic
  and total volatility earn *less*. `volatility: -0.02`.
- Fama, E. F. and French, K. R. (1992). "The Cross-Section of Expected Stock Returns." *Journal of
  Finance* 47(2). Size negative in log market cap, value positive in book-to-market — the two
  optional styles' definitions here. `size: -0.01`, `value: +0.02`.
- Frazzini, A. and Pedersen, L. H. (2014). "Betting Against Beta." *Journal of Financial
  Economics* 111(1). The security market line is flat to downward-sloping once leverage is
  constrained. The prior is left at `beta: 0.0` rather than signed negative: the market column
  already carries the equity premium, and what the orthogonalised `beta` style prices on top of it
  is not the same object the paper measures.

### The annual fundamental styles (Stage C, `specs/alpha_fundamentals.yaml`)

The six optional styles `characteristics.ANNUAL_STYLES`, built from each company's 10-K by
`fundamentals.extract_annual_fundamentals`. The expected signs are the ones the pre-registration
states; these papers are where they come from. The definitions here are simplified to the XBRL
tags EDGAR reliably carries, so each is the papers' idea rather than their exact construction.

- Fama, E. F. and French, K. R. (2015). "A Five-Factor Asset Pricing Model." *Journal of Financial
  Economics* 116(1). Profitability (RMW, operating profitability over book equity) earns a positive
  premium and investment (CMA, asset growth) a negative one. `profitability` is operating income
  over book equity; `investment` is log total-asset growth over the fiscal year.
- Novy-Marx, R. (2013). "The Other Side of Value: The Gross Profitability Premium." *Journal of
  Financial Economics* 108(1). Profitable firms earn more, and profitability is negatively
  correlated with value, so it hedges it. Gross profit is not tagged uniformly in XBRL, so
  `profitability` uses operating income (net income where there is no operating line).
- Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach." *Review of
  Financial Studies* 28(3). The q-factor model: investment-to-assets (negative) and return on
  equity (positive). The source of `investment`'s sign.
- Sloan, R. G. (1996). "Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about
  Future Earnings?" *The Accounting Review* 71(3). Earnings not backed by operating cash flow
  persist less, and high-accrual firms earn less. `accruals` = (net income - operating cash flow)
  / total assets (Sloan scales by average assets; year-end assets here). Expected sign negative.
- Boudoukh, J., Michaely, R., Richardson, M. and Roberts, M. R. (2007). "On the Importance of
  Measuring Payout Yield: Implications for Empirical Asset Pricing." *Journal of Finance* 62(2).
  Total payout (dividends plus repurchases) predicts returns where the dividend yield alone has
  stopped doing so. `payout` = (common dividends + buybacks) / market cap. Expected sign positive.
  One data caveat: about a quarter of the filers tag their dividends only as
  `PaymentsOfDividends` rather than the pre-registered `PaymentsOfDividendsCommonStock`, so their
  `payout` counts buybacks alone.

`earnings_yield` (net income over market cap) is the earnings-to-price value signal of the same
literature (Basu 1977; Fama-French 1992's E/P); `leverage` (long-term debt over assets) carries no
sign prior and is in the set as a risk exposure.

### Conditional quantiles as a regime detector (`scripts/quantile_regime.py`)

- Koenker, R. and Bassett, G. (1978). "Regression Quantiles." *Econometrica* 46(1). The linear
  conditional-quantile model and its estimator, minimising the pinball (check) loss
  `rho_tau(u) = u (tau - 1[u < 0])`. The script fits it walk-forward at `tau = 0.10 ... 0.90` and
  scores it with the same loss, which is strictly consistent for the tau-quantile.
- Adrian, T., Boyarchenko, N. and Giannone, D. (2019). "Vulnerable Growth." *American Economic
  Review* 109(4). Financial conditions move the lower conditional quantile of future GDP growth
  much more than the median or the upper quantile — the asymmetry the script's coefficient table
  looks for in the market factor. (Measured here 2012-2026: not reproduced for HY OAS changes, which
  widen both tails symmetrically; the one ABG-shaped slope is the 13-week change in the 10-year
  yield at 4-13 week horizons.)
- Adrian, T. and Brunnermeier, M. K. (2016). "CoVaR." *American Economic Review* 106(7). Quantile
  regression of a tail quantile on state variables as a measure of systemic risk; the template for
  reading `q_10(t)` as a risk state rather than as a forecast of the return.

## Risk measurement (VaR and ES columns in the metrics table)

- Cornish, E. A. and Fisher, R. A. (1938). "Moments and Cumulants in the Specification of
  Distributions." *Revue de l'Institut International de Statistique* 5(4). The Cornish-Fisher
  quantile expansion.
- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). "VaR without Correlations for
  Portfolios of Derivative Securities." *Journal of Futures Markets* 19(5). Filtered historical
  simulation.
- Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk Measurement Models."
  *Journal of Derivatives* 3(2). VaR coverage tests (not yet implemented).
- Christoffersen, P. (1998). "Evaluating Interval Forecasts." *International Economic Review*
  39(4). Coverage plus independence tests (not yet implemented).
