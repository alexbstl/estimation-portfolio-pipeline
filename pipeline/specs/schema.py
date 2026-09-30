"""
Spec dataclasses for the pluggable pipeline.

Five independent spec types compose into an ExperimentSpec:
  - DataSpec:       where to find prices/returns
  - CovarianceSpec: how to estimate Sigma_t (composed from components)
  - ReturnSpec:     how to estimate mu_t
  - BacktestSpec:   portfolio construction parameters
  - EvaluationSpec: how the finished return series are scored (experiment-wide)
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class DataSpec:
    """Where to find prices/returns data."""
    source: Literal["sp500", "parquet_dir", "dict"] = "sp500"
    path: Optional[str] = None
    start_date: str = "2010-01-01"
    use_historical_constituents: bool = False
    max_weekly_return: float = 1.0
    # A trading day priced for less than this fraction of the usual count is
    # dropped from the panel (``DataConfig.min_day_coverage``); null keeps all.
    min_day_coverage: Optional[float] = 0.5

    # Price data source: "yfinance" (default, no auth) or "alpaca" (requires API keys)
    price_source: Literal["yfinance", "alpaca"] = "yfinance"
    alpaca_paper: bool = True

    fred_api_key: Optional[str] = None
    fred_series: Optional[Dict[str, str]] = None

    # Read FRED series as of when they were published, not the day they
    # describe (``data.macro.RELEASE_RULES``): at a Friday close the daily
    # series give Thursday's value, claims and the Fed balance sheet that
    # Thursday's release, H.10 FX the previous week's, CPI a month-old print.
    # Every macro reader follows it. ``false`` reproduces the observation-date
    # reads, for measuring what the timing does (audit finding 6, R04).
    availability_lag: bool = True


# ---------------------------------------------------------------------------
# Covariance — one sub-spec per component
# ---------------------------------------------------------------------------

@dataclass
class FactorModelSpec:
    """Defines the factor space for each window.

    **Why the characteristic model's defaults are what they are (2026-09-19).**
    ``industries`` and ``styles``' ``rate_beta`` were both added off by default
    on 2026-09-18 and turned on a day later. What the measurement said, on
    ``specs/industry_compare.yaml`` and the residual diagnostics under
    ``scripts/``:

    * The structure left in the characteristic residual *was* sub-industry
      shaped. ``residual_clusters.py`` flagged 33 of the 38 sub-industries at a
      median within-group residual correlation z above 2, 30 of them above 3
      (Regional Banks 0.52, Multi-Family REITs 0.48); with the block on, 5 of
      38 above 2 and 3 above 3.
    * The deployed tradable-minvar book's residual co-movement —
      ``w' Cov(e) w / w' diag(Cov(e)) w``, which is 1.0 exactly when a diagonal
      residual is the whole story — went 1.204 -> 1.062 -> 1.009 across base /
      block / block + ``rate_beta``, and ``residual_structure.py`` run against
      the default model puts the same ratio (``resid_full / pred_diag_e``) at a
      median of 1.002. The out-of-sample level check ``garch_D / pred_diag``
      went 0.91 -> 0.97. A diagonal residual is what
      ``Sigma = B F B' + diag(D)`` assumes, so these are the model's own
      assumption becoming true rather than a tuned number.
    * ``rate_beta`` spans a direction nothing else did: its factor return is
      essentially uncorrelated with the market's (0.04), and it lowers the
      residual co-movement of rate-sensitive baskets that were *not* used to
      build it.
    * Portfolio-side, the honest summary is small. The sub-industry block alone
      is a wash on every champion row; ``rate_beta`` is about +0.02 Sharpe on
      the mean-variance rows and -0.03 on tradable minvar. The case for both is
      the risk model, not the return.
    * ``factor_cov.industry_cov: full`` was priced in the same comparison and
      rejected — 1540 covariances from 104 weekly observations, with
      ``Factor Bias Max`` 21.6 against 2.0 for the diagonal block. The default
      stays ``diagonal``.

    The standing caveat is survivorship: ``constituents`` carries *today's*
    GICS classification, so a reclassified name is filed under its current
    sub-industry for its whole history, and that is sharper with 38 boxes than
    with 12. Point-in-time membership still decides who is in the
    cross-section; only the classification is current. The fix is a
    point-in-time classification, which is queued behind the fundamentals data
    slice (see TODO); until then the caveat is recorded rather than repaired.
    """
    method: str = "pca"           # pca | pca_kalman | fwl | characteristic
    # PCA factors. For the hybrid models (``fwl``, ``characteristic``) this is
    # the number of *residual* PCA factors stacked on the observable block —
    # k in Sigma = X F_char X' + L F_pca L' + D; 0 is allowed for
    # ``characteristic`` and leaves the characteristic block alone.
    #
    # This one field means two different things depending on ``method``: it is
    # K, the total factor count, for ``pca`` (and the other whole-space
    # models); it is k, the *residual* PCA count stacked on top of the known
    # characteristic block, for ``characteristic``. The default (5) is sized
    # for the latter — every spec under ``specs/`` whose covariance is
    # ``pca``/``data_factor_model``/``poet``/``pca_kalman`` sets ``n_factors:
    # 10`` explicitly rather than relying on this default.
    n_factors: int = 5
    jse_pc1: bool = False         # JSE shrinkage of the leading eigenvector
    shrink_all_pcs: bool = False  # JSE shrinkage of every eigenvector
    # pca/pca_kalman: recency weighting of the decomposition, in weeks.
    # None = equal-weighted over the whole window.
    half_life: Optional[int] = None
    # pca_kalman only: the exposure filter's process noise and state decay.
    q_scale: float = 1e-4
    a_diag: float = 1.0
    # characteristic only: which style factors to include. None = the default
    # five, ["beta", "momentum", "reversal", "volatility", "rate_beta"] —
    # `characteristics.DEFAULT_STYLES`, which is the one place the list lives.
    # "rate_beta" (the 52-week slope of the stock's weekly return on the weekly
    # change in the 10-year Treasury yield) is the one style that needs the
    # macro panel, so a run without one — and any spec pinning the pre-
    # 2026-09-19 default — names the other four:
    # `styles: [beta, momentum, reversal, volatility]`. Styles are always built
    # in the module's own order, whatever order the list gives, since each is
    # orthogonalized against the ones before it.
    # `size` (log market cap) and `value` (book-to-market) also exist and are
    # OFF by default. Both read the SEC EDGAR fundamentals slice
    # (`output/data/fundamentals.parquet`, written by
    # `pipeline/data/fundamentals.py`) joined to each weekly date by *filing*
    # date, so naming either means the slice must have been pulled;
    # `CharacteristicFactorModel.prepare` says so in one sentence if it has
    # not. They are priced in `specs/archive/fundamentals_compare.yaml`.
    # Six annual (10-K) styles joined them on 2026-09-24, also OFF by default
    # and read from the same slice: `profitability`, `investment`,
    # `accruals`, `earnings_yield`, `payout`, `leverage`
    # (`characteristics.ANNUAL_STYLES`). Scored in
    # `specs/alpha_fundamentals.yaml` (Stage C).
    styles: Optional[list] = None
    # characteristic only: how far the raw 52-week beta is shrunk toward 1
    # (0.5 = halfway, 0 = the raw regression slope).
    beta_shrink: float = 0.5
    # characteristic only: add a GICS sub-industry dummy block, nested inside
    # the sectors (the sub-industry factor returns of a sector sum to zero,
    # weighted by member count, as the sectors do inside the market). ON by
    # default since 2026-09-19 — see the class docstring for what it is worth
    # and what it costs. It takes K_char from 18 to 56 on the real universe
    # (1 market + 12 sectors + 5 styles + 38 sub-industries), and the block
    # gets its own diagonal-only slice of F (`factor_cov.industry_cov`).
    # `industries: false` restores the pre-2026-09-19 column set.
    industries: bool = True
    # characteristic only: how many members a sub-industry needs — in
    # `constituents` to get a column at all, and in a date's cross-section for
    # that column to be live there. Below it the names are pooled into their
    # sector and the column is all-zero for that date, exactly as an empty
    # sector column is.
    industry_min_members: int = 5
    # characteristic only: how the residual PCA block's variances are
    # estimated. "sample" (the default) is the top-k eigenvalues of the
    # residual panel's own covariance, which is what `F_pca` has always been.
    # "debiased" replaces them with the spiked-covariance estimate of what
    # each sample eigenvector direction is worth *out* of sample, and hands
    # the difference back to `D` so that each name's total residual variance
    # is unchanged. ON by default since 2026-09-20, as part of the "simple
    # model" (see `FactorCovSpec`), and the case for it is a measurement: the
    # residual PCA block's out-of-sample bias statistic is 0.42 on both
    # deployed books where a calibrated block gives 1, and `D`'s is 1.22
    # (minvar) / 1.84 (alpha) where it should also be 1, while the two
    # *together* are 1.06 / 1.25 — the residual side is split wrong rather
    # than mis-levelled, and this is the setting that calibrates the two
    # halves separately instead of leaving them to cancel. It changes nothing
    # for any other factor model: only `characteristic` reads it.
    # See `factor_models.CharacteristicFactorModel` and the README's
    # idiosyncratic-variance section.
    pca_variance: str = "debiased"     # sample | debiased
    # characteristic only: which week's exposures the weekly cross-sectional
    # regression reads. This is a correctness switch, not a tuning knob.
    #
    #   "lagged" (the default since 2026-09-21) is standard practice (Barra
    #       USE4): r_t on X_{t-1}, exposures and 1/sigma weights both from the
    #       previous weekly date, on the names with a return at t and an
    #       exposure row at t-1. A name that entered the index at t has no
    #       exposure known before the week and is dropped for that week.
    #   "contemporaneous" is what the model did before that date: r_t on X_t,
    #       the exposures computed AT t. Three of the five styles embed week
    #       t: `reversal` is the cumulative return of weeks t-3..t, so the
    #       response is inside its own regressor, and `volatility` / `beta` /
    #       `rate_beta` each carry week t as one of their 26 or 52
    #       observations. The result is not subtle — over 663 weeks of the
    #       real panel `reversal`'s factor return is +1.44%/wk at t = 56, the
    #       cross-sectional R^2 is 0.60 against 0.44, and the residual panel
    #       the model fits `D` and the residual PCA on is understated by a
    #       factor of 1.47. It is kept as a value only so that the comparison
    #       specs scored before the flip still reproduce; nothing new should
    #       use it.
    #
    # A third value, "lagged_styles" — only the five style columns from t-1,
    # the dummies, weights and cross-section still from t — existed for the
    # length of the comparison that decided this and was removed with the
    # flip. It sat about 20% of the way back toward "contemporaneous" on every
    # calibration number, because its weights and its cross-section still saw
    # week t, so it was a residue of the bug rather than a third convention.
    # The README's exposure-timing section keeps what it measured.
    #
    # The FORECAST is the same under both: `loadings` is X_T, the window-end
    # exposures, which are known at T and are what week T+1 is forecast with.
    # See `factor_models.CharacteristicFactorModel` and the README's
    # characteristic-model section.
    exposure_timing: Literal["contemporaneous", "lagged"] = "lagged"

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExposureSpec:
    """How to estimate factor exposures B_t.

    ``raw`` (the default) takes the factor model's own loadings, so the factor
    block of Sigma is built from the same estimate as its factor returns and
    residuals. ``ols`` regresses each asset on the window's factor returns —
    identical to ``raw`` for a PCA model, whose scores are orthonormal.
    ``kalman`` smooths the loadings over the window with a per-asset filter and
    is *not* consistent with the rest of Sigma; use the ``pca_kalman`` factor
    model instead if you want filtered exposures.
    """
    method: str = "raw"           # raw | ols | kalman
    q_scale: float = 1e-4
    a_diag: float = 1.0

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorCovSpec:
    """How to estimate the factor covariance F_t.

    Methods: ``sample`` (equal-weighted over the window), ``macro``
    (macro-conditioned leading variances) and ``vix`` (sample or EWMA F scaled
    by where VIX stands in the window, by one exponent or by one per
    factor-model block).

    The default is ``vix`` with one exponent per block of F — ``gamma_named:
    1.25`` over the named characteristic factors (market, sectors, styles, and
    the sub-industries) and ``gamma_pca: 0.75`` over the residual PCA factors —
    on r = VIX_t / window median. ``gamma`` stays 1.0 and is the fallback for a
    model with no blocks (plain PCA). Only F is scaled: D is never touched by
    the VIX. Set ``method: sample`` to restore the plain sample covariance.

    Why ``vix`` at all: of every variant `specs/archive/timing_compare.yaml`
    scored, it was the only one that raised the forecast's correlation with
    realized variance and the only one that held its ranking across the COVID
    split.

    Why 1.25 / 0.75 (2026-09-18): the factor-level fit
    (`scripts/vix_gamma_fit.py`) gives a named-block elasticity of 1.28 / 1.26
    by calendar half and a residual-PCA one of 0.86 / 0.67, with no convex
    knee. The residual PCA exponent is immaterial on every portfolio metric.

    **The "simple model" is the default since 2026-09-20**: a constant
    correlation shrinkage on the named block (its correlations are too strong
    by a constant factor), a steeper calm exponent on it (calm-window
    variances are too high) and ``eig_shrink: "nonlinear"`` (flattens the
    block's spectrum).

    **Re-fitted on the live model 2026-09-24** (``specs/constants_refit.yaml``,
    on the ``LO minvar tradable`` candidate), under two rules, both recorded in
    the spec. Rule 1 (Vol Bias closest to 1) chose ``corr_shrink 0.0``,
    ``gamma_calm_named 2.0`` and was the default briefly; it did not score
    the stress end (top VIX decile 0.99 -> 1.08) or the MZ slope (1.02 ->
    1.44). Rule 2 (the worst of |bias - 1| over all weeks, the calm quintile
    and the top decile, with the MZ slope in [0.85, 1.15]) chose **``0.10`` /
    ``3.0``**, the default since: candidate bias 0.977 / 0.941 / 1.016 on the
    three groups (0.929 / 0.848 / 0.988 at the pre-refit 0.15 / 2.5), MZ slope
    1.13, QLIKE 1.527. See the README's *Re-fitted on the live model*.

    ``half_life`` stays None (a plain sample F). An EWMA base at
    ``half_life: 26`` was scored and rejected: best Sharpe of nine settings but
    the worst QLIKE on three of four rows, and it drags the market factor's
    stress bias 0.99 -> 0.80.

    Options that were built, scored and removed — Ledoit-Wolf linear
    shrinkage, the ``ewma`` / ``ogarch`` / ``dcc`` estimators, the tail hinge
    (``gamma_tail*``, ``knot``, ``width``), the market / industry exponent
    splits and the regime layer — are in ``docs/decisions.md``.
    """
    method: str = "vix"           # sample | macro | vix
    # Nonlinear shrinkage of each *full* block of F (Ledoit-Wolf 2020): keeps
    # the block's sample eigenvectors and replaces each sample eigenvalue by
    # its asymptotically optimal value, estimated with an Epanechnikov kernel
    # on the sample spectrum, which raises the small eigenvalues hard and
    # barely moves the well-separated large ones. The *leading* eigenvalue is
    # kept exactly: it is the market direction, the one the diagnostics say is
    # already calibrated. ON by default since 2026-09-20 ("nonlinear"): it
    # flattens the per-direction bias gradient of the named block that a
    # minimum-variance optimizer deliberately loads on (bottom-10 directions
    # 1.36 -> 1.16, top-10 1.00 -> 1.02) and it improves QLIKE on every row it
    # has been scored on. Honoured by `sample`, `macro` and `vix`.
    # See `factor_cov.shrink_block_eigenvalues`.
    eig_shrink: str = "nonlinear"      # none | nonlinear
    # Shrink each *full* block's CORRELATIONS toward the identity by a constant
    # fraction, variances untouched:
    #   F_block = diag(sd) [ (1 - delta) R + delta I ] diag(sd)
    # which is the same matrix as (1 - delta) S + delta diag(diag(S)), so every
    # variance (and therefore the whole VIX response, which is a diagonal
    # rescaling) is exactly what it was and only the off-diagonals are scaled.
    # PSD for free, and 1.0 leaves a diagonal block. Composes with
    # `eig_shrink` (which runs first).
    #
    # 0.10 since 2026-09-24, re-fitted on the live model by
    # specs/constants_refit.yaml's rule 2 together with the calm exponent at
    # 3.0. It is what holds the stress end: at 0.0 (rule 1's choice, the
    # default briefly) the candidate's top VIX decile under-forecasts at
    # 1.08 and its MZ slope is 1.44; at 0.10 they are 1.02 and 1.13, and the
    # steeper calm exponent puts back the level the shrinkage takes off.
    # The history below is why it was 0.15.
    #
    # Was ON at 0.15 from 2026-09-20: the
    # pairwise fit says 0.10 (scripts/corr_shrink_fit.py) and the portfolio
    # hedge says 0.25, but 0.25 inverts the block's eigen-rank gradient and
    # over-forecasts minimum-variance's middle buckets, so 0.15 is the value
    # that keeps those near 1 while still taking about two-thirds of the stress
    # gain. Honoured by `sample` and `vix`; `macro` does not take it.
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and KEPT AT 0.15,
    # FLAGGED: the pairwise regression now asks for `delta <= 0` (-0.106
    # pooled), the portfolio level for 0.0 (tradable minvar `Vol Bias` 0.918 ->
    # 1.001), the eigen-rank gradient for 0.10, and the hedge cancellation —
    # the error the field exists to correct — for 0.15, whose |predicted -
    # realized| is the smallest of the three on both calendar halves. No value
    # satisfies the conjunction, so the deployed one stays.
    # See `factor_cov.shrink_block_correlations`.
    corr_shrink: float = 0.10
    # The per-direction version of `corr_shrink`, and an INSTRUMENT: OFF by
    # default and not adopted. "nonlinear" applies the Ledoit-Wolf (2020)
    # nonlinear shrinkage to the spectrum of a full block's correlation
    # matrix R, so a direction is lifted by as much as the sample spectrum says
    # its eigenvalue is noise-depressed and no more. R rather than F because
    # the direction a minimum-variance book is exposed to is a near-arbitrage
    # *combination* — market against the tilts held to cancel it — which is a
    # small eigenvalue of the scale-free R. Every variance is kept exactly.
    # Order: `eig_shrink` first, then this, then the constant delta.
    # See `factor_cov.shrink_block_correlation_eigenvalues` and the README.
    corr_eig_shrink: str = "none"      # none | nonlinear
    # Keep R's LEADING eigenvalue at its sample value and shrink the rest, the
    # same exemption `eig_shrink` makes for F's. False shrinks the whole
    # spectrum. Only read when `corr_eig_shrink` is on.
    corr_eig_exempt_leading: bool = True
    window: int = 63              # macro: rolling-variance window (weeks)
    n_factors: Optional[int] = None   # macro: how many leading PCs to condition (None = all)
    ridge_alpha: float = 0.0      # macro: ridge penalty on the variance regression
    # vix: EWMA half-life of the base F in weeks. None (the default) is no
    # decay at all — a plain sample F.
    half_life: Optional[int] = None
    # vix: exponent on the VIX ratio for a factor model that reports no blocks
    # (plain PCA). The whole of F is multiplied by
    # (VIX_t / median(VIX over the window)) ** gamma, so 1.0 moves the factor
    # *variance* one-for-one with VIX and 0.5 moves the volatility with it.
    # It is also what either block exponent below falls back to when null.
    gamma: float = 1.0
    # vix: one exponent per block of F, applied as the diagonal rescaling
    # F -> S F S with S = diag(r ** (g_k / 2)) — correlations kept, zeros kept.
    # ``gamma_named`` covers the named characteristic block (market + sectors +
    # styles, and the sub-industry block), ``gamma_pca`` the residual PCA
    # block. 1.25 / 0.75 are the fitted defaults (see the class docstring).
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and both KEPT. Every
    # lower `gamma_named` improves `Vol Bias` and `% Out` monotonically and buys
    # all of it by under-forecasting the tail (champion stress quintile 1.046
    # -> 1.130 -> 1.195 at 1.25 / 0.95 / 0.75); 1.25 is the only setting with
    # both alpha rows' readings inside [0.95, 1.05]. `gamma_pca: 0.4` against
    # 0.75 is immaterial on every portfolio metric. See the README's
    # *post-timing-fix exponent refit* (`specs/exponent_refit_1.yaml`).
    gamma_named: Optional[float] = 1.25
    gamma_pca: Optional[float] = 0.75
    # vix: a steeper response below a *calm* knot. The log multiplier gains
    #   - (g_calm_k - g_k) * width_calm * softplus((x0_calm - x) / width_calm)
    # with x = log(VIX ratio) and x0_calm = log(knot_calm), so the slope is
    # g_calm_k far below the calm knot and g_k above it: with g_calm_k >= g_k
    # the response *steepens* as the VIX falls below its window median — the
    # shape the calm-bucket bias asks for, the 104-week base F carrying stress
    # weeks that a calm week's multiplier of r ** 1.25 does not remove.
    # `gamma_calm` covers every block, `gamma_calm_named` / `gamma_calm_pca`
    # one each; each falls back to `gamma_calm` and then to the block's own
    # g_k, which is no correction at all. `knot_calm` is in *ratio* units
    # (1.0 = the VIX at its window median); `width_calm` in log-ratio units.
    #
    # ON by default since 2026-09-20, and ON THE NAMED BLOCK ONLY:
    #   gamma_calm_named  3.0  — re-fitted 2026-09-24 on the live model
    #                            (specs/constants_refit.yaml rule 2, with
    #                            corr_shrink 0.10); it was 2.5, twice the body
    #                            exponent, from 2026-09-20 under the
    #                            contemporaneous timing, and 2.0 (rule 1)
    #                            briefly.
    #   the sub-industry block takes no calm term (unless `gamma_calm` is
    #                            set): its dummies are *under*-forecast in calm
    #                            weeks (pooled bias 1.10) where the market is
    #                            over-forecast (0.62), so the steepening that
    #                            fixes the one makes the other worse.
    #   gamma_calm_pca    null — the residual PCA block stays linear at
    #                            `gamma_pca: 0.75`; its own fitted calm slope
    #                            asks for no steepening.
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and kept at 2.5 on
    # the macro champion's calm bucket; superseded by the 2026-09-24 re-fit on
    # the risk-only candidate, where the calm quintile is still over-forecast
    # at 2.5 (bias 0.85) and 3.0 with corr_shrink 0.10 brings it to 0.94.
    gamma_calm: Optional[float] = None
    gamma_calm_named: Optional[float] = 3.0
    gamma_calm_pca: Optional[float] = None
    knot_calm: float = 1.0
    width_calm: float = 0.1

    # The shape of F over the characteristic model's sub-industry block
    # (`factor_model.industries`, on by default), and nothing at all without it.
    # "diagonal" (the default) makes the sub-industries their own diagonal-only
    # block: each keeps its variance, and every covariance — with the market,
    # the sectors, the styles, the residual PCs and each other — is zero.
    # "full" folds them into the named block and estimates the whole 56 x 56
    # from 104 weekly observations; priced on 2026-09-19 and rejected (Factor
    # Bias Max 21.6 against 2.0). It is a statement about F, which is why it
    # lives here; the factor model is what reports the block structure, and
    # `presets.compose` is where the two meet. Every factor-cov estimator
    # honours it, because every one of them imposes `fit.blocks`.
    industry_cov: str = "diagonal"     # diagonal | full

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IdiosyncraticSpec:
    """How to estimate idiosyncratic variances D_t, and whether to shrink them.

    ``shrink`` is a post-processor on the finished D, not part of the estimator:
    ``none`` (the default) leaves D exactly as the estimator produced it, and
    ``group`` shrinks each name's specific volatility toward the mean of its
    peer group, Barra USE4 style — the weight left on a name's own estimate is
    ``1 / (1 + shrink_q * |sigma_i - sigma_bar_g| / Delta_g)``, so ``shrink_q: 0``
    is also a no-op and larger values shrink harder. ``shrink_groups`` picks the
    peer group: ``sector_vol`` is the GICS sector crossed with terciles of
    volatility inside it, ``sector`` the sector alone. See
    ``pipeline/estimation/idio.py::SpecificRiskShrinkage``.
    """
    method: str = "garch"         # garch | sample
    p: int = 1
    o: int = 1                    # GJR leverage order
    q: int = 1
    refit_freq: int = 13          # GARCH refit interval (walk-forward steps)
    # Daily -> weekly variance multiplier for the GARCH forecast. None measures
    # it on the window, per stock, shrunk toward the cross-sectional median
    # (5.0 is the i.i.d. convention).
    weekly_scale: Optional[float] = None
    # How much of that measurement is the stock's *own* ratio, the rest being
    # the cross-sectional median of the same ratio:
    # ``scale_i = scale_shrink * ratio_i + (1 - scale_shrink) * median(ratio)``.
    # 0.5 splits the difference (the default and what the pipeline has always
    # used — it was reachable as ``params.scale_shrink`` before it became a
    # field on 2026-09-20); 1.0 trusts each stock's own 104-week ratio; 0.0
    # gives every name the panel's median. Ignored when ``weekly_scale`` pins
    # a fixed multiplier, and meaningless for ``method: sample``, whose
    # estimate is already weekly.
    scale_shrink: float = 0.5
    # Cores for the GARCH fits (-1 = all). The runner lowers it when it is
    # already running strategies in parallel, so the two levels do not fight.
    n_jobs: int = -1

    # Cross-sectional shrinkage of the finished D (see the class docstring).
    shrink: str = "none"                # none | group
    shrink_q: float = 0.1               # shrinkage constant; 0 is also a no-op
    shrink_groups: str = "sector_vol"   # sector_vol | sector

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResidualSpec:
    """Optional residual-structure step stacked on top of the factor model."""
    method: str = "none"          # none | poet
    C: float = 0.5                # POET threshold constant
    n_factors: Optional[int] = None   # POET residual factors (None = auto)

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SectorStressSpec:
    enabled: bool = False
    lookback: int = 52
    scale: float = 1.0
    cap: float = 3.0


@dataclass
class CovarianceSpec:
    """Covariance estimation specification.

    ``method`` names a registered estimator. Built-in presets:
      - "characteristic": characteristic ("small Barra") exposures + residual
        PCA, with raw exposures — the default (2026-09), with a
        ``factor_model.n_factors`` of 5 residual PCA factors
      - "pca" (alias "data_factor_model"): PCA factors, components as specified
        below (raw exposures by default); the pre-2026-09 default
      - "pca_kalman": PCA factors with Kalman exposures — internally
        inconsistent (see presets.py)
      - "pca_kalman_consistent": the pca_kalman factor model (filtered loadings,
        factor returns re-estimated on them) with raw exposures
      - "poet":       pca + POET residual factors
      - "hybrid_fwl": FWL factor model with raw exposures
      - "factor_model": fully explicit composition from the sub-specs
    """
    method: str = "characteristic"
    factor_model: FactorModelSpec = field(default_factory=FactorModelSpec)
    exposure: ExposureSpec = field(default_factory=ExposureSpec)
    factor_cov: FactorCovSpec = field(default_factory=FactorCovSpec)
    idiosyncratic: IdiosyncraticSpec = field(default_factory=IdiosyncraticSpec)
    residual: ResidualSpec = field(default_factory=ResidualSpec)
    sector_stress: SectorStressSpec = field(default_factory=SectorStressSpec)

    # Extra params passed through to custom (registered) estimators
    params: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

@dataclass
class ReturnSpec:
    """Return estimation specification. ``method`` is a registered return estimator.

    ``basis`` is the factor space the alpha model forecasts in — a factor model
    of its own, fitted on the same training window as the risk model but
    otherwise independent of it. ``None`` (the default) means "use the risk
    model's own factors", which is what every estimator did before the key
    existed. Set it to hold the alpha model fixed while the covariance changes::

        returns: { method: macro_kalman, basis: { method: pca, n_factors: 10 } }

    The sub-spec is a ``FactorModelSpec``, so anything ``covariance.factor_model``
    accepts works here too. See ``pipeline/returns/basis.py``.
    """
    method: str = "risk_only"
    frequency: Literal["weekly", "daily"] = "weekly"
    basis: Optional[FactorModelSpec] = None
    params: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@dataclass
class ConstraintsSpec:
    long_only: bool = True
    dollar_neutral: bool = False
    max_position: float = 0.05
    min_position: float = None       # None = -max_position when not long_only
    gross_exposure: float = None     # max sum(|w|); None = unconstrained
    # ||B'w||_inf <= factor_exp_limit. None (the default) leaves it off: it is
    # meaningless for a factor model with a market intercept column (every
    # entry of B'w then includes sum(w) = 1, so any finite limit below 1 is
    # infeasible — the characteristic model's B is exactly this). It stays
    # available and useful for PCA-family models, whose unit-norm eigenvector
    # columns keep it well below 1 (max|B'w| ~ 0.023 measured on a real window
    # against the old default of 0.20, so turning it off changes nothing for
    # them either).
    factor_exp_limit: float = None
    turnover_limit: float = 0.30

    def to_dict(self) -> dict:
        return {
            "long_only": self.long_only,
            "dollar_neutral": self.dollar_neutral,
            "max_position": self.max_position,
            "min_position": self.min_position,
            "gross_exposure": self.gross_exposure,
            "factor_exp_limit": self.factor_exp_limit,
            "turnover_limit": self.turnover_limit,
        }


@dataclass
class DynamicRASpec:
    enabled: bool = False
    gamma: float = 2.0
    cap: float = 20.0
    floor: float = 0.0


@dataclass
class EligibilitySpec:
    """Which names may be held at a rebalance date, judged on the data up to it.

    Applied by ``backtest.select_window`` through ``universe.eligible_at`` on
    top of point-in-time index membership, a current price and the window's
    own coverage. These used to be full-sample filters in the data layer, so
    later data could remove a name from earlier years (audit A09); only the
    vendor-series defect filter (``DataConfig.max_discontinuities``) is still
    applied over the whole sample.

    * ``min_history_weeks`` — non-NaN weekly returns up to the date (3 years,
      the number the full-sample filter used).
    * ``max_missing`` — missing daily prices inside the name's listed span as
      known at the date (0.20, likewise).
    * ``min_price`` — median price up to the date. **Off by default**, and not
      because a floor is wrong: the price panel is split- and dividend-adjusted
      back from *today*, so a historical adjusted price is not the price that
      was quoted then. NVDA's adjusted 2014 close is about $0.40 after its
      2021 and 2024 splits (40:1 combined), and a point-in-time $1 floor on it
      would exclude the name for splits it had not yet made — a look-ahead of
      its own. The full-sample median hid this by averaging in the later
      prices. Index membership already keeps penny stocks out; set a floor
      only on an unadjusted price panel.

    ``null`` (or 0 / 1.0 for ``max_missing``) turns a test off.

    ``exclude_unclassified`` removes names with no sector in *today's* GICS
    table (``characteristics.has_classification``) — names that left the
    index, which the risk model files under ``Unknown``. Off by default: it is
    a sensitivity switch that measures what applying today's classifications
    to history is worth, not a rule (dropping every name that later left the
    index is a survivorship bias of its own).
    """
    min_history_weeks: Optional[int] = 156
    max_missing: Optional[float] = 0.20
    min_price: Optional[float] = None
    exclude_unclassified: bool = False


@dataclass
class CostsSpec:
    """What the realised P&L pays for trading and for shorting (``pipeline/costs.py``).

    These are debited from the return series; they are not the optimizer's
    ``tc_penalty``, which only shapes the choice of trades and never reaches the
    P&L. Every trade in the ledger pays, the forced ones included (exits, limit
    cuts, unpriced liquidations): a trade the solve did not choose still costs
    the spread.

    ``bps_per_side`` is charged on each |trade weight| (one side: a buy or a
    sale of one name, as a fraction of the book). The default 5 bp is a
    large-cap assumption — half-spread plus commission for S&P 500 names at
    modest size — and is optimistic for small caps, for size, or for stressed
    markets. ``borrow_bps_per_year`` is the general-collateral fee on the short
    side's gross exposure, charged weekly (``/52``); hard-to-borrow names cost
    far more and are not modelled. Both 0 reproduce the gross series.
    """
    bps_per_side: float = 5.0
    borrow_bps_per_year: float = 30.0


@dataclass
class BacktestSpec:
    """Portfolio construction and backtest parameters."""
    strategy: Literal["equal", "minvar", "meanvar"] = "meanvar"
    window_type: Literal["rolling", "expanding"] = "rolling"
    window_weeks: int = 260
    rebalance_freq: int = 1
    # Weeks skipped after the training window before the first rebalance
    # (historically the exposure filter's burn-in; applies regardless of
    # exposure method).
    warmup_weeks: int = 104

    risk_aversion: float = 3.0
    tc_penalty: float = 0.0
    l2_reg: float = 0.0
    tax_multiplier: float = 1.0
    holding_threshold_weeks: int = 52
    # A name can be bought only if it has a daily price on the rebalance date
    # or at most this many trading days (the price panel's own calendar)
    # before it (``backtest.has_current_price``). The vendor stops serving a
    # symbol when it delists or changes ticker, and without this test the
    # optimizer kept buying such names at their last price (audit V01, R01).
    max_stale_days: int = 1
    # What a held position earns in the week its price feed stops for good
    # (``backtest.exit_returns``). The data has no delisting returns: 0.0 (the
    # default) sells at the last price, right for a cash acquisition or a
    # ticker change and optimistic for a failure; Shumway (1997) puts
    # performance-related delistings on NYSE/AMEX at about -30%. The panel
    # cannot tell the two apart, so a non-zero value hits every stop and is an
    # upper bound on the damage (README, "Terminal returns").
    terminal_return: float = 0.0

    constraints: ConstraintsSpec = field(default_factory=ConstraintsSpec)
    dynamic_ra: DynamicRASpec = field(default_factory=DynamicRASpec)
    costs: CostsSpec = field(default_factory=CostsSpec)
    eligibility: EligibilitySpec = field(default_factory=EligibilitySpec)


# ---------------------------------------------------------------------------
# Evaluation — experiment-level, not per strategy
# ---------------------------------------------------------------------------

@dataclass
class EvaluationSpec:
    """How the finished OOS return series are scored."""
    benchmark: str = "spy"          # spy | qqq | equal | risk_parity | <name of a strategy in this experiment>
    # Further benchmarks to score against, each resolved exactly like
    # ``benchmark``. Each one adds a suffixed copy of the relative columns
    # ("Info Ratio vs LO minvar tradable"); the primary ``benchmark`` keeps its
    # unsuffixed columns and stays the one ``rank_by`` sorts on. A strategy name
    # that this experiment does not run is warned about and skipped.
    extra_benchmarks: List[str] = field(default_factory=list)
    rank_by: str = "Info Ratio"     # metrics column used to order the printed/saved tables
    risk_free: str = "treasury_3m"  # macro column with an annualised yield in percent; "" = zero
    # A date that splits the OOS sample into a *selection* window (before it)
    # and a *holdout* window (from it on). ``None`` (the default) is a single
    # full-sample evaluation — what every spec did before the field existed,
    # and bit-for-bit unchanged by it.
    #
    # Why it exists: every champion this project has picked was picked on the
    # full sample, which is also the sample its hyperparameters were tuned on,
    # so the winning row's margin over the field is part selection luck and
    # there is no untouched sample left to say how much. With this set,
    # ``evaluate`` scores all three windows, ``rank_by`` ranks on the selection
    # window only, and the holdout numbers are printed beside the ranked rows
    # so that they are read *after* the choice is made rather than as part of
    # making it. Nothing in the pipeline ranks, filters or tunes on the holdout
    # window — that is the whole discipline the field is here to support, and
    # it only holds if the holdout is looked at once.
    holdout_start: Optional[str] = None


# ---------------------------------------------------------------------------
# Experiment (top-level)
# ---------------------------------------------------------------------------

@dataclass
class ExperimentSpec:
    """Data config, default specs, and per-strategy overrides that deep-merge with them."""
    name: str = "experiment"
    output_subdir: Optional[str] = None

    data: DataSpec = field(default_factory=DataSpec)
    covariance: CovarianceSpec = field(default_factory=CovarianceSpec)
    returns: ReturnSpec = field(default_factory=ReturnSpec)
    backtest: BacktestSpec = field(default_factory=BacktestSpec)
    evaluation: EvaluationSpec = field(default_factory=EvaluationSpec)

    strategies: Dict[str, Dict[str, Any]] = field(default_factory=dict)
