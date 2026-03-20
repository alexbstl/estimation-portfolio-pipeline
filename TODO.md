# TODO — Estimation & Portfolio Pipeline

Organized by the **estimator vs strategy** separation: estimator quality (is the signal predictive?) should be measurable independently of portfolio construction (given a signal, how well do we harvest it?).

---

## Done: Refactor FactorModelEstimator — pluggable B_t estimation

`ExposureConfig.exposure_method` now controls how B_t is estimated: `"kalman"` (default, per-asset Kalman filter), `"ols"` (OLS regression), `"pca_raw"` (raw PCA loadings). Config key renamed from `kalman:` to `exposure:` (YAML accepts both for backwards compat).

- [x] **Add `exposure_method` config parameter**
- [x] **`"pca_raw"`**: raw PCA loadings, no filtering
- [x] **`"ols"`**: per-asset OLS regression
- [x] **Keep `"kalman"` as-is**
- [x] **Initial 2×2 test result**: all three exposure methods produce **identical OOS results** (Sharpe 0.855, 2yr daily RA15). The exposure Kalman is not adding value — OLS and PCA Raw are 2x faster.

Remaining:

- [ ] **Full 2×2 comparison**: {Kalman mu, OLS mu} × {Kalman B_t, raw PCA B_t} to confirm across estimators
- [ ] **Consider removing exposure Kalman as default** if full comparison confirms no benefit

---

## Estimator Evaluation (measure signal quality directly)

- [ ] **Information Coefficient (IC)**: rank correlation of predicted mu vs realized returns each period. Track rolling IC over time to see regime dependence.
- [ ] **Hit rate**: fraction of stocks where sign(mu) matches sign(realized return)
- [ ] **IC decay**: how quickly does the signal lose predictive power? Measure IC at 1w, 2w, 4w horizons
- [ ] **Signal-to-noise decomposition**: what fraction of mu variation is persistent vs noise?
- [ ] **Compare mu_sources head-to-head**: robust_kalman vs dual_kalman vs BL vs luenberger on IC/hit rate, independent of any portfolio

## Estimator Improvements

### Covariance ($Σ_t = B_t F_t B_t^\top + D_t$)

#### Exposure estimation (B_t)

Currently running N independent K-state Kalman filters to smooth PCA loadings within each window (`run_kalman_filter` in `filtering.py`). This is N×K states total — same job as the dual Kalman's C_t tracking but with a conditional independence assumption (asset i's loadings don't depend on asset j's).

- [x] **OLS baseline for B_t**: implemented as `exposure_method="ols"`. Sharpe 0.828 vs Kalman 0.855 — small gap, 2.3x faster.
- [x] **PCA raw baseline**: implemented as `exposure_method="pca_raw"`. Sharpe 0.840 — middle ground.
- [ ] **Reduced-rank regression**: compare against partial least squares (PLS) or reduced-rank regression for B_t estimation — these directly optimize for predictive loadings rather than variance-explained loadings.
- [ ] **Blume-style beta shrinkage**: shrink individual asset betas (loadings) toward cross-sectional mean (1.0 for market factor). Different target than JSE (which shrinks eigenvector toward uniform direction). Apply as post-processing on B_t after PCA extraction. Vasicek (1973) / Blume (1975).

#### Factor covariance (F_t)

- [ ] **O-GARCH on factors** (quick win): univariate GARCH on each of the K=10 factor returns → F_t = diag(σ²_f1,t, ..., σ²_fK,t). Already have GARCH infrastructure for D_t; reuse it for factors. Assumes PCA factors are orthogonal (true by construction within each window). Captures intra-window factor vol dynamics with zero new dependencies.
- [ ] **DCC-MGARCH on factors**: time-varying F_t via `arch.multivariate` on K=10 factor returns. Adds two scalar parameters (a, b) on top of O-GARCH to model time-varying factor correlations. More relevant if switching to named/economic factors (market, size, value, momentum) whose correlations genuinely shift. For PCA factors, correlation rotation is second-order since factors are re-extracted each rolling window.
- [ ] **Multi-scale estimation (sequential Kalman)** (moderate): decompose factor returns into slow + medium components by running the existing robust Kalman twice with different timescales. Step 1: run slow filter (half-life ~1yr, `a_diag ≈ 0.987`, small `q_scale`) to extract x_slow,t. Step 2: run fast filter (half-life ~8w, `a_diag ≈ 0.917`) on the residuals (observed - x_slow) to get x_med,t. Covariance: F_t = F_low,t + F_med,t (additive, bands approximately uncorrelated). Mu: get mu_slow (high IC, low magnitude) and mu_med (noisier, more actionable) — can weight differently in optimizer or use different RA per component. No new code beyond combination logic; literally the existing filter run twice.
- [ ] **Multi-scale estimation (block state-space)** ⚠️ *complex*: formal joint estimation via expanded state vector [x_slow, x_med] with block-diagonal transition and observation matrix [I, I]. Single Kalman pass, 2K-dimensional state. Gives optimal decomposition given parameters; fit a_slow, a_fast, q_slow, q_fast, r via MLE on factor returns. Cleaner than sequential but doubles state dimension — matters more if applied at asset level (2N) rather than factor level (2K=20). Natural evolution from sequential approach once validated.
- [ ] **Multi-scale covariance (wavelets)** ⚠️ *complex*: full spectral decomposition via MODWT/Daubechies (`pywt`). Low (>26w), medium (4-26w), high (<4w) bands with scale-appropriate estimators. Most principled but heaviest implementation. Consider only if sequential Kalman approach validates the multi-scale hypothesis.
- [ ] **Daily PCA**: run PCA on daily returns (shorter lookback, more adaptive to regime changes). Tradeoff: noisier factors, may need fewer PCs or stronger shrinkage. Try shorter weekly windows first.
- [ ] **Factor count sweep**: n_factors=10 is default; sweep 5-15 and measure impact on both covariance accuracy and downstream portfolio
- [ ] **JSE eigenvector shrinkage**: turned off by default (`jse_pc1=False`). Currently applied in `_fit_pca_window()` before exposure estimation — affects `pca_raw` directly, `kalman` indirectly (via initialization), and `ols` not at all (only through factor scores). Should be refactored into the exposure estimation path if re-enabled. Test with `shrink_all_pcs=True` as well.
- [ ] **Fix Ledoit-Wolf placement**: `shrink_factor_covariance()` currently applies LW to the factor covariance F — but F is diagonal by PCA construction, so LW is meaningless there. LW should be applied to the full sample covariance Σ = BFB' + D, or not at all. Currently off by default (`ledoit_wolf=False`).
- [ ] **Non-linear shrinkage** (Ledoit-Wolf 2020 analytical): better for high-dimensional settings

### Factor count / selection (K=10 is likely too many)

Current `var_threshold: 0.80` selects K by explained variance of returns — but in a 500-stock universe, idiosyncratic vol dominates, so you may need 10 PCs to hit 80% even if only 3 carry signal. PCs 4-10 are probably fitting noise, especially in shorter windows (104w).

- [ ] **Marchenko-Pastur test**: compare sample eigenvalues against the MP upper bound λ+ = σ²(1 + √(N/T))² for a random matrix of the same dimensions (N stocks, T weeks). Only retain eigenvalues exceeding λ+. Directly answers "how many factors are statistically distinguishable from noise?" Key refs: Laloux et al. (1999), Bouchaud & Potters.
- [ ] **Tracy-Widom test**: more refined than MP — tests whether each successive eigenvalue is significant given the bulk distribution. Accounts for finite-sample corrections. Available in `sklearn.utils` or direct computation.
- [ ] **Eigenvalue stability across windows**: for each PC k, measure correlation of loadings (B_t column k) between adjacent rolling windows. If loadings scramble window-to-window, that PC is noise. Could track as a diagnostic alongside the backtest.
- [ ] **Per-factor IC**: compute IC (rank correlation of B @ e_k * mu_k vs realized returns) for each factor individually. Drop factors with IC indistinguishable from zero. This ties factor selection to signal quality rather than variance explained.
- [ ] **Scree plot diagnostic**: add eigenvalue scree plot to notebooks — visual check for the elbow. Compare against MP null overlay.
- [ ] **Adaptive K**: let K vary per window based on MP or Tracy-Widom, rather than fixing globally. Fewer factors in calm markets (structure is simpler), more in crisis (additional factors become significant). **Note:** adaptive K is incompatible with the exposure Kalman (state dimension changes break filter continuity). If pursuing adaptive K, either (a) validate that OLS baseline for B_t works (no exposure Kalman needed), or (b) reinitialize the filter each time K changes (loses accumulated state). This is another argument for the OLS baseline experiment.
- [ ] **Run MP diagnostic first**: before committing to adaptive K, log the MP-implied K per window across the full backtest history and see how much it varies. If K is consistently 3-5, just fix it there and keep the existing infrastructure.

Reducing K has downstream benefits: smaller Kalman state, more tractable DCC/O-GARCH, less overfitting in mu estimation, and the multi-scale decomposition stays lightweight. If K drops to 3-4, a generalized GARCH structure (O-GARCH or DCC) on factors could potentially replace much of the current covariance estimation — the factor covariance F_t and idiosyncratic D_t would both be GARCH-driven, unifying the two estimation paths.

### Return estimation (μ)

- [ ] **Robust Kalman tuning**: sweep `df` (currently 3), `q_scale`, `a_diag` on IC metric rather than portfolio Sharpe
- [ ] **Kalman burn-in sensitivity**: 26 vs 52 vs 78 weeks — does longer burn-in improve IC or just delay OOS start?
- [ ] **Ensemble mu**: weighted average of multiple mu_sources (e.g., 0.5*robust_kalman + 0.5*dual_kalman). Diversification of signal.
- [ ] **Cross-sectional normalization**: z-score mu across assets before feeding to optimizer (removes level effects, focuses on relative ranking)
- [ ] **Macro-conditioned mu**: condition return estimates on macro regime (VIX level, yield curve slope, credit spreads)

---

## Strategy / Portfolio Construction (given a signal, how well do we harvest it?)

### Risk aversion & constraints

- [ ] **RA fine sweep**: RA=15 was best of {3, 10, 15}; sweep 10-25 in steps of 2.5 with IC-validated signal
- [ ] **Dynamic RA on 2yr daily**: dynRA showed promise on 3yr; try gamma sweep on the 2yr daily champion
- [ ] **Max position sweep**: 0.03 is current; try 0.02-0.05
- [ ] **Turnover limit interaction**: how does turnover_limit interact with tc_penalty? One may be redundant.
- [ ] **Factor exposure limit**: 0.20 is default — is this binding? Tighter/looser?

### Transaction costs & tax

- [ ] **tc_penalty sweep**: 0.0002 is current; calibrate against realistic brokerage costs
- [ ] **Tax multiplier calibration**: 2.0 is current; what's the actual short-term vs long-term capital gains ratio?
- [ ] **Holding threshold**: 52w matches US tax law; but does the penalty structure actually reduce ST turnover enough to matter?

### Rebalance frequency

- [ ] **Monthly rebalance** (rebalance_freq=4): further reduction in trading
- [ ] **Adaptive rebalance**: only trade when signal change exceeds a threshold (no-trade zone)

### Benchmark & evaluation

- [ ] **Freeze mu experiment**: save mu predictions, then sweep RA/constraints with frozen signal to isolate strategy effect
- [ ] **Capacity analysis**: at what AUM does the strategy's alpha get eaten by market impact?
- [ ] **Sector/industry attribution**: where is alpha coming from? Which GICS sectors drive returns?
- [ ] **Regime analysis**: separate performance in high-VIX vs low-VIX, expansion vs recession

---

## Infrastructure & Data

- [ ] **Suppress DPP warnings**: fortnightly strategies trigger cvxpy DPP warnings on every step — either restructure the problem to be DPP-compliant or suppress cleanly
- [ ] **GARCH caching**: already implemented but could be more aggressive (cache across configs with same GARCH spec)
- [ ] **Parallel backtests**: strategies are independent — could run on multiple cores
- [ ] **Live constituent data**: hanshof repo last updated 7 months ago; need a more reliable ongoing source
- [ ] **International extension**: apply same pipeline to non-US universes (STOXX 600, Nikkei 225)

---

## Completed

- [x] Robust Kalman (Student-t) mu_source
- [x] Dual Kalman and Robust Dual Kalman
- [x] Daily mu estimation with weekly PCA
- [x] Dynamic risk aversion (VIX-conditioned)
- [x] Tax-aware sell penalty
- [x] Transaction cost penalty in optimizer
- [x] Historical S&P 500 constituents (hanshof + riazarbi repos)
- [x] Extended history backtest (1999-present)
- [x] Short-term holding metrics (ST Turnover %, ST Weight %)
- [x] Student-t and FHS VaR/ES risk metrics
- [x] True 1/N EW benchmark (bypass optimizer)
- [x] Fix fortnightly return calculation (forward-fill weights)
