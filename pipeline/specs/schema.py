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
    min_price: float = 1.0
    max_weekly_return: float = 1.0

    # Price data source: "yfinance" (default, no auth) or "alpaca" (requires API keys)
    price_source: Literal["yfinance", "alpaca"] = "yfinance"
    alpaca_paper: bool = True

    fred_api_key: Optional[str] = None
    fred_series: Optional[Dict[str, str]] = None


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
    # not. They are priced in `specs/fundamentals_compare.yaml`.
    # Six annual (10-K) styles joined them on 2026-09-24, also OFF by default
    # and read from the same slice: `profitability`, `investment`,
    # `accruals`, `earnings_yield`, `payout`, `leverage`
    # (`characteristics.ANNUAL_STYLES`). Scored in
    # `specs/alpha_fundamentals.yaml` (Stage C).
    styles: Optional[list] = None
    # characteristic only: how far the raw 52-week beta is shrunk toward 1
    # (0.5 = halfway, 0 = the raw regression slope).
    beta_shrink: float = 0.5
    # characteristic only: what to do with the ~150 names in the `Unknown`
    # sector dummy — historical index members that are not in today's
    # `constituents` and so have no GICS sector at all.
    #   "none" (the default) leaves them pooled in the `Unknown` column.
    #   "sic"  gives each of them the sector its SEC filer SIC code maps to
    #          (`characteristics.apply_sector_fallback`), leaving it without a
    #          sub-industry. Needs the EDGAR slice. A partial answer to the
    #          point-in-time classification caveat in this class's docstring:
    #          SIC is a 1987 taxonomy of what a filer makes, it is coarse, and
    #          it is not GICS — but it is fixed at registration, so unlike
    #          today's GICS label it cannot encode anything that happened after
    #          the date it is used at.
    sector_fallback: Literal["none", "sic"] = "none"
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
    (macro-conditioned leading variances), ``ewma`` (exponentially weighted
    weekly), ``ogarch`` (GJR-GARCH variances on daily factor returns, EWMA
    correlations), ``dcc`` (the same variances, DCC(1,1) correlations) and
    ``vix`` (sample or EWMA F scaled by where VIX stands in the window, by one
    exponent or by one per factor-model block).

    The default is ``vix`` with one exponent per block of F — ``gamma_named:
    1.25`` over the named characteristic factors (market, sectors, styles) and
    ``gamma_pca: 0.75`` over the residual PCA factors — on r = VIX_t / window
    median. ``gamma`` stays 1.0 and is the fallback for a model with no blocks
    (plain PCA), which has no named / residual-PCA split to make. Only F is
    scaled: D is never touched by the VIX. Set ``method: sample`` to restore
    the plain sample covariance.

    Why ``vix`` at all: of every variant `specs/timing_compare.yaml` scored, it
    was the only one that raised the forecast's correlation with realized
    variance and the only one that held its ranking across the COVID split.

    Why 1.25 / 0.75 rather than a uniform 1.0 (2026-09-18). The corrected
    factor-level fit — `scripts/vix_gamma_fit.py` run on realized factor
    returns from the model's own cross-sectional solve — gives a named-block
    elasticity of 1.28 (first half of the rebalance dates) and 1.26 (second),
    and a residual-PCA one of 0.86 / 0.67, with no convex knee. On the
    portfolios the top-VIX-decile forecast bias goes 1.07 -> 0.99 (`GE 1.5
    RA2`) and 1.09 -> 1.00 (`LO RA2`) with the calm quintiles unchanged; the
    champion `GE 1.25 RA3` moves 0.765 -> 0.755 Sharpe (noise) and 1.520 ->
    1.492 QLIKE. `LO minvar`'s tail stays under-forecast at 1.34, which is a D
    / cross-term problem rather than an F exponent. The residual PCA exponent
    is immaterial on every metric (0.75 and 1.0 are indistinguishable); it is
    set to the fitted value. The convex option (``gamma_tail``) stays off: the
    corrected fit asks for a straight line. See the README and TODO.

    **The "simple model" is the default since 2026-09-20.** Two further
    options correct the two constant errors the 2026-09-20 regime diagnosis
    found in the named block, and a third flattens what is left of its
    spectrum. All three are now on:

    * ``corr_shrink: 0.15`` — the block's correlations are too strong by a
      constant factor. The hedge minimum-variance actually holds (its market
      leg against the sector/style tilts held against it) is predicted at
      about -0.86 and realized at about -0.65, in every VIX bucket and in both
      calendar halves, so the error is a *level* error and one number is the
      whole of what the data asks for. The pairwise fit
      (``scripts/corr_shrink_fit.py``, with the variance calibration divided
      out) says ``delta = 0.10``; minimum-variance's hedge wants 0.25, but at
      0.25 the side effect on the spectrum **inverts** the block's
      eigen-rank gradient (bottom-10 directions 1.36 under-forecast -> 0.75
      over-forecast) and minvar's middle buckets go to a systematic
      over-forecast. 0.15 keeps those middle buckets near 1 and still takes
      about two-thirds of the stress gain.
    * ``gamma_calm_named: 2.5`` — calm-window variances are too high. The
      market factor's bias is 0.52 in the calmest quintile of the VIX ratio
      against 0.99 in the stressed one, because an equal-weighted 104-week
      base F carries the stress weeks behind a calm window and ``r ** 1.25``
      at r = 0.72 does not take them out. The fitted calm slope is about twice
      the body slope on the core, which at ``gamma_named: 1.25`` is 2.5.
      **The named block only** — ``gamma_calm_industry`` and
      ``gamma_calm_pca`` are both null, so the sub-industry block (whose calm
      error runs the other way) and the residual PCA block (which asks for no
      steepening and is immaterial either way) keep one straight line on both
      sides of the knot. See the field comments below.
    * ``eig_shrink: "nonlinear"`` — the named block's remaining per-direction
      gradient, with the leading (market) eigenvalue left exactly as it is.

    The first two are separate dials because they are separate errors, and
    they had to be scored together: correcting the correlations alone unmasks
    the calm variances rather than fixing them, and minimum-variance's calm
    calibration before either was the two errors cancelling. Measured together
    on ``specs/simple_model_compare.yaml`` (four base rows x nine settings),
    they take ``LO minvar tradable``'s pooled forecast bias from 1.136 to
    about 1.06 and the deployed champion's calmest-quintile bias from 0.77 to
    0.91 with its stress bucket left at 0.99, at no cost in Sharpe on the
    alpha rows. The one cost is the factor-level median (``Factor Bias
    Median`` 1.226 -> 1.331 with the calm exponent on), which is what
    excluding the sub-industries is aimed at.

    ``half_life`` stays None (no decay: a plain sample F). An EWMA base at
    ``half_life: 26`` is the other way to stop a calm window carrying its
    stress weeks and was rejected: best Sharpe of the nine, *worst* QLIKE on
    three of the four rows, and it drags the market factor's stress bias 0.99
    -> 0.80 — it buys the level by making the timing worse, which is the
    opposite of what the VIX estimator is for. Note also that ``half_life``
    is a hand-set constant here and has never been fitted.

    **The regime layer is built and off by default** (``regime_method:
    "none"``, 2026-09-20). It is the one correction that is *not* a constant:
    state-conditional per-factor variances on the named blocks, with the
    correlations still pooled across states and shrunk. See the field comments
    below and ``pipeline/estimation/regime.py``.

    **``gamma_market`` splits the named exponent in two, and is off by
    default** (2026-09-21). One exponent over the market factor and the sector
    and style tilts holds their two variances — and the covariance between
    them, which is the hedge minimum-variance actually runs — at a fixed
    relative size in every VIX state, and the measurement says that is the
    error left in stress. See the field comment below.

    **``gamma_industry`` completes that split, and is off by default**
    (2026-09-21). With it the named block's three groups — the market column,
    the sector and style tilts, and the 38 sub-industry dummies — each have
    their own body exponent, as they already each have their own calm and tail
    ones. It exists because the sub-industries were the reason the
    market/tilt split could not be adopted: they rode `gamma_named` down with
    the tilts, and they are the one group the factor-level fit says is
    *under*-forecast (pooled bias 1.49, g* 3.3). See the field comment below.

    See the field comments below, the README, and ``TODO.md`` for what is
    still open (the granularity of the calm exponent across blocks).
    """
    method: str = "vix"           # sample | macro | ewma | ogarch | dcc | vix
    # Linear shrinkage of each *full* block of F toward a scaled identity
    # (Ledoit-Wolf 2004): every eigenvalue moved the same fraction `lw_alpha`
    # of the way toward the grand mean, `null` for the analytical intensity.
    ledoit_wolf: bool = False
    lw_alpha: Optional[float] = None
    # Nonlinear shrinkage of the same full block (Ledoit-Wolf 2020), and the
    # alternative to `ledoit_wolf` rather than a companion to it — asking for
    # both is an error. "nonlinear" keeps the block's sample eigenvectors and
    # replaces each sample eigenvalue by its asymptotically optimal value,
    # estimated with an Epanechnikov kernel on the sample spectrum, which
    # raises the small eigenvalues hard and barely moves the well-separated
    # large ones; linear shrinkage lifts all of them by one intensity and so
    # degrades the factor-level calibration of the block while fixing the
    # portfolio-level one. The *leading* eigenvalue is kept exactly: it is the
    # market direction, the one the diagnostics say is already calibrated, and
    # the one the k-frame's James-Stein step is aimed at. ON by default since
    # 2026-09-20 ("nonlinear"): it flattens the per-direction bias gradient of
    # the named block that a minimum-variance optimizer deliberately loads on
    # (bottom-10 directions 1.36 -> 1.16, top-10 1.00 -> 1.02) and it improves
    # QLIKE on every row it has been scored on. Honoured by `sample`, `macro`
    # and `vix`; `ewma`, `ogarch` and `dcc` do not take it and drop it
    # silently, as they always have.
    # See `factor_cov.shrink_block_eigenvalues`.
    eig_shrink: str = "nonlinear"      # none | nonlinear
    # Shrink each *full* block's CORRELATIONS toward the identity by a constant
    # fraction, variances untouched:
    #   F_block = diag(sd) [ (1 - delta) R + delta I ] diag(sd)
    # which is the same matrix as (1 - delta) S + delta diag(diag(S)), so every
    # variance (and therefore the whole VIX response, which is a diagonal
    # rescaling) is exactly what it was and only the off-diagonals are scaled.
    # PSD for free — a convex combination of the block and its own diagonal —
    # and 1.0 leaves a diagonal block. It is the *third* shrinkage of a full
    # block and the only one that is not about the eigenvalue spectrum: it
    # composes with `eig_shrink` (which runs first) but not with `ledoit_wolf`,
    # whose lift toward mu I weakens the same correlations with the variances
    # moved as a side effect; asking for both raises. One delta covers every
    # full block, there being exactly one under the default model. ON at 0.15
    # since 2026-09-20: the pairwise fit says 0.10 (scripts/corr_shrink_fit.py)
    # and the portfolio hedge says 0.25, but 0.25 inverts the block's
    # eigen-rank gradient and over-forecasts minimum-variance's middle buckets,
    # so 0.15 is the value that keeps those near 1 while still taking about
    # two-thirds of the stress gain. Honoured by `sample` and `vix`; `macro`,
    # `ewma`, `ogarch` and `dcc` do not take it and drop it silently.
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and KEPT AT 0.15,
    # FLAGGED: the compromise above was struck between three readings and there
    # are now four, pointing at four values. The pairwise regression asks for
    # `delta <= 0` (delta_hat -0.106 pooled, -0.191 pre-2020, -0.033 from 2020 —
    # it changed SIGN with the timing fix, so the block's correlations are now
    # *under*-predicted); the portfolio level asks for 0.0 (tradable minvar's
    # `Vol Bias` 0.918 -> 1.001 and QLIKE 1.571 -> 1.498); the eigen-rank
    # gradient asks for 0.10 (at 0.15 the bottom-10 directions of F_char read
    # 0.822 / 0.836 by calendar half, past the 0.85 line this field was stopped
    # at, where 0.10 reads 0.928 / 0.931); and the hedge cancellation — the
    # error the field exists to correct — asks for 0.15, whose |predicted -
    # realized| is the smallest of the three on BOTH halves (0.013 / 0.025
    # against 0.013 / 0.055 at 0.10 and 0.063 / 0.116 at 0.0). No value
    # satisfies the conjunction, so the deployed one stays.
    # See `factor_cov.shrink_block_correlations`.
    corr_shrink: float = 0.15
    # The per-direction version of `corr_shrink`, and an INSTRUMENT: it is OFF
    # by default and has not been adopted. Where `corr_shrink` raises every
    # small eigenvalue of a full block's correlation matrix R by the same
    # constant delta, "nonlinear" applies the Ledoit-Wolf (2020) analytical
    # nonlinear shrinkage to R's own spectrum, so a direction is lifted by as
    # much as the sample spectrum says its eigenvalue is noise-depressed and no
    # more. R rather than F because the direction a minimum-variance book is
    # exposed to is a near-arbitrage *combination* — one unit of market against
    # the sector and style tilts held to cancel it — which is a small
    # eigenvalue of the scale-free correlation matrix, not of the covariance
    # whose spectrum is dominated by how big the market factor is. The shrunk R
    # is put back on the unit diagonal before the standard deviations go back
    # on, so every variance is exactly what it was. Composes with everything
    # except `ledoit_wolf` (which asking for both raises, as with
    # `corr_shrink`): `eig_shrink` first, then this, then the constant delta.
    # See `factor_cov.shrink_block_correlation_eigenvalues` and the README.
    corr_eig_shrink: str = "none"      # none | nonlinear
    # Keep R's LEADING eigenvalue at its sample value and shrink the rest, the
    # same exemption `eig_shrink` makes for F's. R's leading eigenvalue is the
    # block's average co-movement — the market and what moves with it — which
    # the per-bucket diagnostics say is already calibrated (market stress bias
    # 0.99) and which the k-frame's James-Stein step is aimed at; it is also a
    # spike the kernel density behind the oracle formula is not built for.
    # False shrinks the whole spectrum. Only read when `corr_eig_shrink` is on.
    corr_eig_exempt_leading: bool = True
    window: int = 63              # macro: rolling-variance window (weeks)
    n_factors: Optional[int] = None   # macro: how many leading PCs to condition (None = all)
    ridge_alpha: float = 0.0      # macro: ridge penalty on the variance regression
    # ewma/ogarch/dcc/vix: EWMA half-life in weeks. None means the estimator's
    # own default, which is 26 weeks for ewma/ogarch/dcc and *no decay at all*
    # for vix — a plain sample F, which is what ``vix`` scales unless a
    # half-life is asked for explicitly.
    half_life: Optional[int] = None
    p: int = 1                    # ogarch/dcc: GARCH order
    o: int = 1                    # ogarch/dcc: GJR leverage order
    q: int = 1                    # ogarch/dcc: GARCH order
    refit_freq: int = 13          # ogarch/dcc: refit interval (walk-forward steps)
    # ogarch/dcc: daily -> weekly variance multiplier for the GARCH forecast.
    # None measures it on the window, per factor (5.0 is the i.i.d. convention).
    weekly_scale: Optional[float] = None
    # vix: exponent on the VIX ratio for a factor model that reports no blocks
    # (plain PCA). The whole of F is multiplied by
    # (VIX_t / median(VIX over the window)) ** gamma, so 1.0 moves the factor
    # *variance* one-for-one with VIX and 0.5 moves the volatility with it.
    # It is also what either block exponent below falls back to when set to
    # null. D is never scaled by the VIX, whatever these are.
    gamma: float = 1.0
    # vix: one exponent per block of F, applied as the diagonal rescaling
    # F -> S F S with S = diag(r ** (g_k / 2)) — correlations kept, zeros kept.
    # ``gamma_named`` covers the named characteristic block (market + sectors +
    # styles), ``gamma_pca`` the residual PCA block; neither is about D.
    # 1.25 / 0.75 are the fitted defaults (see the class docstring); null on
    # either falls back to ``gamma``, which is the old single-gamma estimator.
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and both KEPT,
    # FLAGGED. The bias-calibrated fit is flatter than both — `g*` 0.95 on the
    # named block and NEGATIVE (-0.44) on the residual PCA one — and
    # `specs/exponent_refit_1.yaml` scored seven settings of the pair against
    # the calm hinge on four base rows. Every lower `gamma_named` improves
    # `Vol Bias` and `% Out` monotonically (champion 0.940 -> 0.965 -> 0.986 and
    # 24.3% -> 8.6% -> 2.5% at 1.25 / 0.95 / 0.75) and buys all of it by
    # under-forecasting the tail: the champion's stress quintile and top decile
    # go 1.046 / 0.990 -> 1.130 / 1.102 -> 1.195 / 1.192, and 1.25 is the only
    # setting with both alpha rows' readings inside [0.95, 1.05]. The reason one
    # number cannot come down is that the fit reads THREE — market column 1.221,
    # tilts 0.921, sub-industries 0.969 — and the market leg is the largest
    # gross piece of a minimum-variance book, already under-forecast in stress
    # at 1.25 (bias 1.188). `gamma_pca: 0.4` against 0.75 is immaterial on every
    # portfolio metric, as it has been at every scoring. See the README's
    # *post-timing-fix exponent refit*.
    gamma_named: Optional[float] = 1.25
    gamma_pca: Optional[float] = 0.75
    # vix: the sub-industry block's own BODY exponent. Until 2026-09-21 the 38
    # sub-industry dummies took `gamma_named` on the body of the curve and were
    # told apart only below the calm knot (`gamma_calm_industry`) and above the
    # tail one (`gamma_tail_industry`), which made the body exponent one number
    # for three groups that the factor-level fit says are three:
    #
    #     market       g* 1.24     the intercept column, already calibrated
    #     tilts        g* 0.70     the 17 sectors and styles, over-forecast
    #     industries   g* 3.3      the 38 dummies, badly UNDER-forecast
    #                              (pooled bias 1.49 on the body-and-tail side)
    #
    # so lowering `gamma_named` to fix the tilts lowered the sub-industries too
    # and pushed `Factor Bias Median` 1.227 -> 1.238 / 1.248. That coupling is
    # what this field removes: with `gamma_industry` set, `gamma_named` is the
    # tilts' number alone (the market's being `gamma_market`) and the three
    # groups of the named block each have their own body exponent, exactly as
    # they already each have their own calm and tail ones.
    #
    # `null` (the default) means "inherit `gamma_named`", which is the
    # estimator above bit for bit. Resolution is by block LABEL — the fit's own
    # `industry` block, not a column-name prefix — so a factor model with no
    # sub-industry block simply has nowhere to put it and is unaffected. The
    # two hinges follow it: unset, `gamma_tail_industry` / `gamma_calm_industry`
    # fall back to the block's own body exponent, which is now `gamma_industry`
    # rather than `gamma_named`, so moving the body cannot bend a curve nobody
    # asked to bend (the same rule `gamma_market`'s hinges follow).
    gamma_industry: Optional[float] = None
    # vix: the market column of the named block, told apart from the sector and
    # style *tilts*. `gamma_named` is one number for eighteen columns that are
    # not one thing — the market factor and the tilts a minimum-variance book
    # hedges it with — and the fit says so: the market column's body elasticity
    # is about 1.2 against the tilts' 0.85, and in the top VIX quintile the
    # market factor's forecast bias is 0.99 where the sector + style leg's is
    # 0.65. The cross term between them picks up r ** ((g_m + g_t) / 2), so
    # g_t < g_m is the one way a diagonal rescaling can predict LESS hedge
    # cancellation in stress; one exponent scales the market leg, the tilt leg
    # and their covariance together and leaves the cancellation ratio constant
    # in r by construction.
    #
    # `null` (the default) means "inherit the named block", which is the
    # estimator above bit for bit. Set, it applies to the column NAMED "market"
    # — `factor_cov.MARKET_COLUMN`, asserted by name and not by position — and
    # a factor model with no such column (plain PCA, the FWL ETF model) raises
    # rather than having some other column singled out.
    gamma_market: Optional[float] = None
    # vix: bend the response convex above a knot in the VIX ratio. The log
    # multiplier on factor k's variance becomes
    #   phi_k(x) = g_k x + (g_tail_k - g_k) * width * softplus((x - x0) / width)
    # with x = log(VIX ratio), x0 = log(knot) and softplus(z) = log(1 + e^z),
    # so the slope rolls from g_k below the knot to g_tail_k above it over
    # ``width`` in log-ratio units (width -> 0 is a hard hinge), and the curve
    # is convex whenever g_tail_k >= g_k. ``gamma_tail`` covers both blocks,
    # ``gamma_tail_named`` / ``gamma_tail_pca`` one each; each falls back to
    # ``gamma_tail`` and then to that block's own g_k, which is no convexity at
    # all and is the default. ``knot`` is in *ratio* units (1.4 = the VIX 40%
    # above its window median).
    # `gamma_tail_industry` mirrors `gamma_calm_industry` below; nothing has
    # been measured on it, but the two hinges are the same construction
    # mirrored and one of them resolving over three blocks while the other
    # resolved over two would be a difference with no reason behind it.
    # `gamma_tail_market` is the market column's own tail exponent, matching
    # `gamma_market` above; unset it falls back to `gamma_tail_named`, then to
    # `gamma_tail`, then to the market's OWN body exponent — that last step is
    # what keeps "no tail term" meaning no tail term on a column whose body
    # exponent `gamma_market` has moved.
    gamma_tail: Optional[float] = None
    gamma_tail_named: Optional[float] = None
    gamma_tail_market: Optional[float] = None
    gamma_tail_industry: Optional[float] = None
    gamma_tail_pca: Optional[float] = None
    knot: float = 1.4
    width: float = 0.1
    # vix: the mirror image, below a *calm* knot. The log multiplier gains
    #   - (g_calm_k - g_k) * width_calm * softplus((x0_calm - x) / width_calm)
    # with x0_calm = log(knot_calm), so the slope is g_calm_k far below the calm
    # knot and g_k above it: with g_calm_k >= g_k the response *steepens* as the
    # VIX falls below its window median, which is a concave bend (the tail's is
    # convex) and the shape the calm-bucket bias asks for — the 104-week base F
    # carries stress weeks that a calm week's multiplier of r ** 1.25 does not
    # remove. `gamma_calm` covers every block, `gamma_calm_named` /
    # `gamma_calm_industry` / `gamma_calm_pca` one each; each falls back to
    # `gamma_calm` and then to that block's own g_k, which is no correction at
    # all on that block.
    # `knot_calm` is in *ratio* units (1.0 = the VIX at its window median);
    # `width_calm` falls back to `width`. Composes with the tail: each hinge has
    # died away where the other lives, so turning the calm side on leaves the
    # calibrated tail where it is.
    #
    # ON by default since 2026-09-20, and ON THE NAMED BLOCK ONLY. `null`
    # means "no calm term at all" — the block keeps one straight line, its own
    # `g_k`, below the knot as well as above it — and that is what the other
    # two blocks get:
    #   gamma_calm_named    2.5  — twice the body exponent, which is what the
    #                              calm-window fit asks for on the market +
    #                              sector + style core (g* 1.74 / 0.85 there,
    #                              4.99 / 1.19 on the market column alone).
    #   gamma_calm_industry null — the 38 sub-industry dummies are *under*-
    #                              forecast in calm weeks (pooled bias 1.10)
    #                              where the market is over-forecast (0.62), so
    #                              the steepening that fixes the one makes the
    #                              other worse. This is the field the
    #                              2026-09-20 write-up left open as the
    #                              "granularity" piece.
    #   gamma_calm_pca      null — the residual PCA block stays linear at
    #                              `gamma_pca: 0.75`. Its own fitted calm slope
    #                              (0.85 against a body of 0.95) asks for no
    #                              steepening, and the block is immaterial on
    #                              every portfolio metric either way. NOTE that
    #                              every row of specs/simple_model_compare.yaml
    #                              was measured at `gamma_calm_pca: 1.0` (a
    #                              mild steepening, 1.0 against a body of
    #                              0.75), so this default is not bit-identical
    #                              to any row there; the difference is small
    #                              and is reported in the README.
    #   gamma_calm_market   null — the market column takes `gamma_calm_named`
    #                              like the rest of its block. Set, it is the
    #                              market's own calm exponent; unset with
    #                              `gamma_calm_named` and `gamma_calm` both
    #                              null it is the market's OWN body exponent,
    #                              i.e. no calm term, and not `gamma_named`.
    #
    # RE-SCORED 2026-09-21 under `exposure_timing: lagged` and KEPT AT 2.5,
    # FLAGGED. The per-factor calm fit asks for 0.745 pooled (1.306 H1 / 0.388
    # H2), and `specs/exponent_refit_1.yaml` scored the hinge against the body
    # exponent rather than on its own, which is the only way to read it: the
    # hinge is a steepening RELATIVE to the body, so lowering `gamma_named`
    # at a fixed 2.5 makes the calm side relatively steeper. Weakening it is
    # worse in every bucket on every row — the champion's calm bucket goes
    # 0.879 to 0.763 at `gamma_calm_named: 1.5` and to 0.702 with the term off,
    # with the tail no better either way — and no setting in the family reaches
    # the [0.90, 1.10] calm band in the second calendar half, where 2.5 is the
    # steepest response available and the closest to it. The body exponent is
    # invisible below the knot (the calm bucket reads 0.877-0.879 at every
    # `gamma_named` from 0.75 to 1.25), which is exactly what the hinge is for.
    gamma_calm: Optional[float] = None
    gamma_calm_named: Optional[float] = 2.5
    gamma_calm_market: Optional[float] = None
    gamma_calm_industry: Optional[float] = None
    gamma_calm_pca: Optional[float] = None
    knot_calm: float = 1.0
    width_calm: Optional[float] = None
    # vix: the REGIME LAYER — state-conditional per-factor variances on the
    # named blocks of F, off by default. Everything above is a curve in the VIX
    # ratio and therefore a statement about the *level* of factor risk: one
    # exponent multiplies all 18 named variances by the same power of r, so
    # their relative sizes are the window's in every state. The measurement the
    # layer answers is that they are not — with minimum-variance's own weights
    # the realized sector+style variance relative to the market's is about 0.45
    # in calm weeks and 0.19 in stress, against a predicted 0.45 everywhere
    # (scratchpad `corr_legs.py`, 2026-09-20).
    #
    #   regime_method  "none" (default), "vix_state" or "vix_soft".
    #     "vix_state"  a hysteresis state machine on r splits every week into
    #                  calm or stress; each named factor's variance is then its
    #                  window variance times c_k in calm and rho_k c_k in
    #                  stress, where rho_k is that factor's stress/calm variance
    #                  ratio (estimated on the expanding history of weekly
    #                  factor returns, James-Stein shrunk toward its block's
    #                  pooled ratio, clipped to [1, 25]) and c_k normalizes the
    #                  pair so the window's own variance is preserved. The
    #                  CORRELATIONS are untouched — pooled over states and
    #                  shrunk by `corr_shrink` — because the correlation error
    #                  was measured as a level error in every bucket and a
    #                  state-conditional 18 x 18 correlation from ~64 stress
    #                  weeks is not estimable.
    #     "vix_soft"   the continuous cousin: a sigmoid stress weight
    #                  w_t = sigmoid((log r - log threshold) / regime_width) and
    #                  a multiplier rho_k ** w_t times c_k. It is the per-factor
    #                  VIX gamma done as a two-point response, and it converges
    #                  on "vix_state" as the width goes to zero.
    # `regime_threshold` is in *ratio* units (1.4 = the VIX 40% above its window
    # median, the same place `knot` sits); `regime_hysteresis` is how far below
    # it r has to fall before the state leaves stress, which is what stops the
    # state flickering across the threshold; `regime_width` is the soft method's
    # roll-over distance in log-ratio units. `regime_replace_exponent` sets the
    # body, tail and calm exponents to ZERO on exactly the blocks the layer
    # prices (named + sub-industry), so the two state variances carry the whole
    # of their VIX response and `gamma_pca` is left acting alone on the residual
    # PCA block; false composes the two instead, the exponent setting the level
    # and the layer the per-factor shape. Read only by `vix`, and a no-op on a
    # factor model that reports no blocks (plain PCA has no named block).
    # See `pipeline/estimation/regime.py`.
    regime_method: str = "none"        # none | vix_state | vix_soft
    regime_threshold: float = 1.4
    regime_hysteresis: float = 0.15
    regime_width: float = 0.15
    regime_replace_exponent: bool = False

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
class CalibrationSpec:
    """Post-processing that rescales F and D by the model's own recent bias.

    ``none`` (the default) leaves Sigma exactly as the components built it.
    ``vra`` is Barra's volatility regime adjustment measured on the equal-weight
    portfolio over each step's active names: the trailing ``window`` rebalance
    steps give ``lambda = sqrt(mean(realized^2 / predicted))``, clipped to
    ``[floor, cap]``, and then ``F *= lambda^2`` and ``D *= lambda^2``.
    ``mode: total`` uses one lambda for both blocks (a pure level correction);
    ``mode: blocks`` measures the factor part and the residual part separately.
    See ``pipeline/estimation/calibration.py``.
    """
    method: str = "none"          # none | vra
    window: int = 26              # past rebalance steps the bias is measured over
    mode: str = "total"           # total | blocks
    floor: float = 0.5
    cap: float = 2.0

    # Extra keyword arguments for custom implementations; built-in settings
    # have their own fields above.
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameSpec:
    """Optional k-frame presentation of the finished factor block.

    On by default (2026-09), with ``rank: mp`` and ``shrink: jse_pc1``:
    ``B F B'`` is rewritten in its own orthonormal eigenframe ``Q Lambda Q'``
    — the same matrix to machine precision — after which:

    ``rank: mp``   drops the frame directions whose eigenvalue falls below the
                   Marchenko-Pastur noise edge ``mean(D) (1 + sqrt(N/T))^2 *
                   mp_scale`` and folds their variance into D, so trace(Sigma)
                   is preserved and the active factor count varies per window.
                   ``rank: none`` keeps every direction.
    ``shrink``     names a registered frame shrinkage — ``none`` or ``jse_pc1``
                   (James-Stein on the leading frame vector), or one registered
                   from a notebook. It runs after rank selection. The leading
                   frame vector is the leading direction of the *whole model's*
                   eigenframe — the market-like direction of ``B F B'`` as a
                   whole, not a PCA eigenvector living inside the residual
                   block of a hybrid model.

    Off by default (2026-09-17): the jse_pc1 hook estimates the eigenvector
    noise from the retained frame eigenvalues only, with no bulk, so its
    coefficient sits near one and the measured MP + JSE gain is not the
    shrinkage working as intended. ``frame: {enabled: true, rank: mp,
    shrink: jse_pc1}`` turns the presentation on explicitly.

    See ``pipeline/estimation/frame.py``.
    """
    enabled: bool = False
    rank: str = "mp"              # none | mp
    shrink: str = "jse_pc1"       # registered frame shrinkage name
    mp_scale: float = 1.0         # multiplier on the MP noise edge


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
    calibration: CalibrationSpec = field(default_factory=CalibrationSpec)
    frame: FrameSpec = field(default_factory=FrameSpec)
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
    method: str = "bl"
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

    constraints: ConstraintsSpec = field(default_factory=ConstraintsSpec)
    dynamic_ra: DynamicRASpec = field(default_factory=DynamicRASpec)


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
