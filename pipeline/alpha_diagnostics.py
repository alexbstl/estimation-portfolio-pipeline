"""Score the alpha signal on its own, before the optimizer gets to it.

Sharpe scores mu and Sigma together and the constraint set on top of both.
``pipeline/risk_diagnostics.py`` pulls Sigma out of that; this module pulls mu
out of it. The question it exists to answer is the one a portfolio-level
ranking cannot: when a re-selection has zero rank correlation between its
selection and holdout windows, is that because the signals have no edge, or
because they have one and the implementation throws it away?

Three measurements, each reading the per-step files the walk-forward loop
writes (``backtest/factor_forecast.parquet``, ``mu.parquet``, ``sigma.parquet``,
``oos_weights.parquet`` — see ``pipeline/backtest.py``):

1. **Factor-forecast accuracy.** The alpha here is a factor-timing signal: the
   Kalman family forecasts the ten PCA factor returns and the loadings turn
   that into ``mu = L f_hat``. So the first question is whether ``f_hat`` beats
   zero at all — per factor and pooled, by correlation with what the factor
   actually did, by sign hit rate, and by a Mincer-Zarnowitz regression of the
   realized return on the forecast. If the forecast is noise, nothing
   downstream can be anything else.

2. **Information coefficient.** The cross-sectional version of the same
   question, one level down: each rebalance, the rank correlation between mu
   over the active universe and what those names went on to return. This is
   where a factor forecast that is right in aggregate but useless across stocks
   would show up, and it is the ``IC`` of the fundamental law.

3. **Transfer coefficient.** What survives the optimizer. The unconstrained
   mean-variance book is ``w ∝ Sigma^-1 mu``, which for a diagonal Sigma is
   ``w_i ∝ mu_i / sigma_i^2``; the transfer coefficient (Clarke, de Silva &
   Thorley 2002) measures how close the book the optimizer actually returned is
   to that, as the cross-sectional correlation between risk-adjusted forecasts
   ``mu_i / sigma_i`` and risk-adjusted weights ``w_i sigma_i``. It is 1 for
   the unconstrained book by construction and falls as constraints, turnover
   limits and transaction-cost penalties bind. A strategy with a positive IC
   and a transfer coefficient of 0.1 has a signal and an implementation
   problem; one with an IC of zero has neither to argue about.

**A premium is not a timing signal, and measurement (1) does not score one.**
``factor_accuracy`` correlates ``f_hat_t`` with ``f_real_t`` *through time*. A
forecast built from a shrunk long-run premium (``pipeline/returns/factor_premia.py``)
barely moves from one rebalance to the next, so that correlation is ~0/0 by
construction and says nothing about whether the premium is real. The question
for a premium is about *levels*: did the factors this model expected to pay
actually pay, and by how much. ``premium_accuracy`` is that measurement — per
factor a forecast level against a realized level with a Newey-West t, and
pooled the cross-factor correlation of the two level vectors plus the
information ratio of holding the forecast as a factor-space portfolio. For a
timing signal the two tables agree; for a premium only the second is
meaningful.

Those three combine in the Grinold-Kahn (2000) fundamental law,
``IR ≈ IC × sqrt(BR) × TC``, which ``grinold_kahn`` reports against the
realized information ratio. Read the *gap*, not the level: see that function's
docstring for why breadth is the weak link for a factor-timing signal and why
the table reports two breadth assumptions rather than one.

**mu and the factor forecast are the same statement.** Every estimator that
fills ``ReturnEstimate.factor_forecast`` builds its mu as ``loadings @ f_hat``
with the stacked residual factors zeroed. So the "IC of the factor
part" and the IC of the full mu are not two numbers here — they are one, and
the asset-level IC is exactly the factor forecast seen through L. They would
separate only for an estimator that added an asset-space term on top of the
factor projection, and there is none; if one is ever added, the loadings will
have to be saved per step to tell the two apart.

**Conditioning.** Every measurement is also reported by VIX bucket, by calendar
half and — when the spec set ``evaluation.holdout_start`` — by selection and
holdout window. The VIX buckets follow the convention the risk work already
uses (``scripts/vix_gamma_fit.py``): the ratio of the VIX to its median over
the trailing 104 weeks, cut at its own quintiles, with the top decile reported
separately as an overlapping sixth bucket.

**Standard errors.** Rebalance rows are serially dependent — the filter state
persists, and so does the market. Factor-accuracy standard errors come from a
circular block bootstrap over blocks of ``BLOCK_WEEKS`` consecutive weeks
(resampling whole rows, so the factors keep their contemporaneous
correlation), and the IC's t-statistic uses a Newey-West standard error of its
mean at ``NEWEY_WEST_LAGS`` lags. Neither is a small correction: at one
rebalance a fortnight, a naive standard error on ~320 rows understates by
enough to turn a t of 1.3 into a t of 2.

Cited in ``docs/sources.md``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .run_manifest import manifest_outputs, read_manifest

WEEKLY_FREQ = 52

# Horizons the decay tables run over, in weeks after the rebalance date. The
# backtest stores realized factor returns for exactly this many weeks.
HORIZONS = tuple(range(1, 9))

# Block bootstrap: the block is stated in *weeks* and converted to rebalance
# rows against the frame's own spacing, so a weekly and a biweekly strategy get
# the same amount of dependence inside one block. Eight weeks is two months —
# past the horizon any of these signals claims to work at.
BLOCK_WEEKS = 8
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0

# Bartlett lags for the Newey-West standard error of the mean IC. Four
# rebalances is two months at the deployed biweekly cadence.
NEWEY_WEST_LAGS = 4

# The VIX ratio's trailing window, in weeks: the same 104 the training windows
# and ``VixScaledFactorCov`` use.
VIX_WINDOW_WEEKS = 104

# Where the calendar is cut in two. 2020 puts the COVID crash and everything
# after it on one side, which is the split the rest of the project's half-sample
# work uses.
CALENDAR_SPLIT = "2020-01-01"

# Column prefixes in ``factor_forecast.parquet``; see
# ``backtest.factor_forecast_row``.
FORECAST_PREFIX = "f_hat_"
REALIZED_PREFIX = "f_real_w"

# Files ``scripts/alpha_signal.py`` writes into a strategy directory, beside
# ``backtest/`` (which holds one run's outputs and nothing else).
SIGNAL_FILE = "alpha_signal.parquet"
FACTOR_ACCURACY_FILE = "factor_accuracy.parquet"
BY_HORIZON_FILE = "alpha_by_horizon.parquet"
BY_GROUP_FILE = "alpha_by_group.parquet"
GRINOLD_KAHN_FILE = "grinold_kahn.parquet"
PREMIUM_ACCURACY_FILE = "premium_accuracy.parquet"


# ---------------------------------------------------------------------------
# Reading what the backtest wrote
# ---------------------------------------------------------------------------

def load_signals(bt_dir) -> dict:
    """The per-step signal files of one strategy, by short name.

    ``{"mu", "sigma", "weights", "factor_forecast"}``, each a date-indexed
    frame or None when the strategy wrote no such file — ``risk_only`` writes
    no factor forecast, and a directory from before these files existed writes
    none of them. Every caller here tolerates a None rather than failing, so a
    mixed experiment scores the rows it can.

    When the directory has a run manifest, only the files it lists are read
    (``run_manifest.manifest_outputs``): a file it does not list belongs to no
    finished run. A directory from before manifests is read as it stands.
    """
    from pathlib import Path

    bt_dir = Path(bt_dir)
    names = {"mu": "mu.parquet", "sigma": "sigma.parquet",
             "weights": "oos_weights.parquet",
             "factor_forecast": "factor_forecast.parquet"}
    has_manifest = read_manifest(bt_dir) is not None
    listed = manifest_outputs(bt_dir)
    out = {}
    for key, filename in names.items():
        path = bt_dir / filename
        readable = filename in listed if has_manifest else path.exists()
        frame = pd.read_parquet(path) if readable else None
        if frame is not None:
            frame.index = pd.DatetimeIndex(frame.index)
        out[key] = frame
    return out


def factor_names(forecast_frame: pd.DataFrame) -> list:
    """The basis's factor names, in column order, off the ``f_hat_`` columns."""
    return [column[len(FORECAST_PREFIX):] for column in forecast_frame.columns
            if column.startswith(FORECAST_PREFIX)]


def forecast_and_realized(forecast_frame: pd.DataFrame, horizon: int = 1):
    """``(f_hat, realized)`` as two aligned ``(T, K)`` frames for one horizon.

    ``f_hat`` is the stored forecast unchanged — a one-week expected factor
    return, the same vector whatever the horizon. ``realized`` is the
    *cumulative* factor return over weeks ``1..horizon`` after the rebalance
    date, formed by summing the stored per-week realized returns.

    Summing, not compounding: a factor return in this basis is a linear
    projection of the week's asset returns, so the projection of several weeks'
    returns is the sum of their projections. That identity is what makes the
    horizon-``h`` number a statement about the same factor — the loadings were
    held at the rebalance date for every one of the weeks (see
    ``backtest.factor_forecast_row``).

    A row missing any of its ``horizon`` weeks (the last few rebalance dates)
    is NaN in ``realized`` and drops out of every statistic below.
    """
    columns = factor_names(forecast_frame)
    f_hat = forecast_frame[[FORECAST_PREFIX + name for name in columns]]
    f_hat.columns = columns

    realized = None
    for h in range(1, horizon + 1):
        week = forecast_frame[[f"{REALIZED_PREFIX}{h}_{name}" for name in columns]]
        week.columns = columns
        realized = week if realized is None else realized + week
    return f_hat, realized


# ---------------------------------------------------------------------------
# Small statistics, all NaN-tolerant
# ---------------------------------------------------------------------------

def _pair(x, y):
    """The two arrays on the entries where both are finite."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def correlation(x, y, method: str = "pearson") -> float:
    """Pearson or Spearman correlation over the finite pairs; NaN if degenerate."""
    x, y = _pair(x, y)
    if len(x) < 3:
        return np.nan
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def sign_hit_rate(forecast, realized) -> float:
    """Share of the pairs whose signs agree, over the pairs with two signs.

    A forecast of exactly zero is not a directional call and is left out, which
    matters for a sparse Phi: counting zeros as hits or misses would score the
    sparsity rather than the signal.
    """
    f, r = _pair(forecast, realized)
    live = (f != 0) & (r != 0)
    if live.sum() == 0:
        return np.nan
    return float((np.sign(f[live]) == np.sign(r[live])).mean())


def mincer_zarnowitz(forecast, realized) -> tuple:
    """OLS of realized on forecast with an intercept -> ``(slope, intercept, r2)``.

    The forecast-evaluation regression (Mincer & Zarnowitz 1969): a forecast
    that is right on average *and* scaled right has slope 1 and intercept 0. A
    slope above 1 says the forecast has the direction but understates the
    magnitude — which is the usual shape for a shrunk signal and is harmless,
    since the optimizer only needs the cross-section ranked. A slope near zero
    says the forecast carries no information about the realized value at all.

    ``r2`` is the regression's, which for a single regressor is the squared
    correlation — reported because it is the units the question "how much of
    next week does this explain" is usually asked in, not because it is a
    second piece of information.
    """
    f, r = _pair(forecast, realized)
    if len(f) < 3 or f.std() == 0:
        return np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(f, r, 1)
    corr = np.corrcoef(f, r)[0, 1]
    return float(slope), float(intercept), float(corr ** 2)


def newey_west_se(values, lags: int = NEWEY_WEST_LAGS) -> float:
    """Newey-West standard error of the *mean* of a serially dependent series.

    ``sqrt(S / n)`` with ``S = gamma_0 + 2 sum_l (1 - l/(lags+1)) gamma_l`` the
    Bartlett-weighted long-run variance (Newey & West 1987). With ``lags = 0``
    this is the ordinary standard error of the mean; the IC of a filtered
    signal is positively autocorrelated, so the ordinary one is too small and
    the t-statistic built on it is too large.

    The long-run variance can come out negative in a short sample, which is not
    a variance; it is floored at ``gamma_0 / n`` (the no-correlation answer)
    rather than at zero, so the standard error stays usable.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    gamma0 = float(e @ e) / n
    total = gamma0
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        total += 2.0 * weight * float(e[lag:] @ e[:-lag]) / n
    return float(np.sqrt(max(total, gamma0) / n))


def multiple_comparison_bar(n_signals: int, alpha: float = 0.05) -> float:
    """The |t| a signal must clear when it was picked as the best of ``n_signals``.

    Bonferroni: each of the ``n_signals`` is tested at ``alpha / n_signals``
    two-sided, so the chance that *any* of them passes by luck is at most
    ``alpha``. The threshold is the normal quantile, because every t this module
    reports is a mean over a Newey-West standard error and is read against the
    normal:

        t* = Phi^-1(1 - alpha / (2 n))        n = 1 -> 1.96,  n = 9 -> 2.77

    Why it exists: the pre-registered bar of Stages A and B was ``t > 2``, which
    is right for *one* signal. Scoring nine, keeping the best and then testing
    it at 5% gives a false pass under the null more than one time in three, not one
    in twenty (``1 - 0.95**9`` = 0.37 for nine independent tries).

    Šidák's ``1 - (1 - alpha)**(1/n)`` is the alternative. It is exact when the
    n tests are independent and a hair less strict (0.00568 against 0.00556 per
    test at n = 9; t 2.766 against 2.773). Bonferroni is used because the nine
    Stage B signals are *not* independent — they are variants of one estimator
    on one sample — and Bonferroni's bound holds under any dependence, where
    Šidák's needs an assumption (positive orthant dependence) nobody has
    checked here. At n = 9 the two differ in the third digit, so the choice is
    about stating the weaker assumption, not about the number. Both are
    conservative when the tests are strongly correlated; that is the price of
    not having to model the correlation.
    """
    n = int(n_signals)
    if n < 1:
        raise ValueError(f"n_signals must be at least 1, got {n_signals!r}")
    return float(norm.ppf(1.0 - alpha / (2.0 * n)))


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

def rows_per_block(index: pd.DatetimeIndex, block_weeks: int = BLOCK_WEEKS) -> int:
    """How many rebalance rows make up ``block_weeks`` weeks of calendar time.

    The frames here are indexed by rebalance date, not by week, so a block
    stated in weeks has to be converted against the frame's own spacing — the
    median gap between consecutive rows. At least one row, so a block never
    degenerates into an i.i.d. bootstrap by accident.
    """
    if len(index) < 2:
        return 1
    spacing_days = float(np.median(np.diff(index.values).astype("timedelta64[D]")
                                   .astype(float)))
    weeks = max(spacing_days / 7.0, 1e-9)
    return max(1, int(round(block_weeks / weeks)))


def block_bootstrap_se(statistic, n_rows: int, block_rows: int,
                       n_boot: int = N_BOOTSTRAP,
                       seed: int = BOOTSTRAP_SEED) -> pd.Series:
    """Bootstrap standard errors of ``statistic``, resampling blocks of rows.

    ``statistic(rows)`` takes an integer index array and returns a Series of
    scalars — every statistic at once, so one resample pays for the whole
    table and the entries keep their joint sampling variation.

    The resampling is the *circular* block bootstrap (Politis & Romano 1992):
    draw ``ceil(n / block)`` starting rows uniformly, take ``block``
    consecutive rows from each wrapping around the end, and trim back to ``n``.
    Whole rows move together, so the factors keep the contemporaneous
    correlation they had on the day, and consecutive rows stay consecutive
    inside a block, so the serial dependence of a filtered signal survives.
    Wrapping is what makes every row equally likely to be drawn; without it the
    first and last rows of the sample are underweighted.

    Returns the standard deviation of the bootstrap distribution, entry by
    entry, with NaN where a statistic was undefined in most resamples.
    """
    rng = np.random.RandomState(seed)
    n_blocks = int(np.ceil(n_rows / block_rows))
    offsets = np.arange(block_rows)

    draws = []
    for _ in range(n_boot):
        starts = rng.randint(0, n_rows, size=n_blocks)
        rows = ((starts[:, None] + offsets[None, :]).ravel() % n_rows)[:n_rows]
        draws.append(statistic(rows))
    return pd.DataFrame(draws).std(axis=0)


# ---------------------------------------------------------------------------
# 1. Factor-forecast accuracy
# ---------------------------------------------------------------------------

def _pooled(f_hat: np.ndarray, realized: np.ndarray) -> tuple:
    """Every factor's pairs in one sample, each factor standardised first.

    Pooling raw values would let the factor with the largest variance decide
    the pooled number: PC1's weekly return is an order of magnitude larger than
    PC10's, so a pooled correlation on the levels is PC1's correlation with a
    little noise added. Standardising each column by its own mean and standard
    deviation — computed on whatever sample is being pooled, so a bootstrap
    resample standardises by its own — makes the pooled statistic the average
    *relationship* rather than the average number.
    """
    def standardise(block):
        mean = np.nanmean(block, axis=0)
        std = np.nanstd(block, axis=0)
        std = np.where(std > 0, std, np.nan)
        return (block - mean) / std

    return standardise(f_hat).ravel(), standardise(realized).ravel()


def _accuracy_stats(f_hat: np.ndarray, realized: np.ndarray, names: list) -> pd.Series:
    """Every per-factor and pooled accuracy number, flat, for the bootstrap.

    Keys are ``"<name>|<stat>"``, which ``factor_accuracy`` unstacks into the
    table. One function so that a bootstrap resample recomputes all of them
    from the same resampled rows.
    """
    out = {}
    columns = list(names) + ["Pooled"]
    for j, name in enumerate(columns):
        pooled = name == "Pooled"
        f, r = _pooled(f_hat, realized) if pooled else (f_hat[:, j], realized[:, j])
        slope, intercept, r2 = mincer_zarnowitz(f, r)
        out[f"{name}|Corr"] = correlation(f, r)
        out[f"{name}|Hit"] = sign_hit_rate(f, r)
        # Standardising each factor before pooling makes the pooled regression
        # slope identical to the pooled correlation — both sides have unit
        # variance, so there is nothing left for the slope to say. It is
        # reported as NaN rather than as a second copy of ``Corr``; the
        # per-factor slopes above are where the calibration question is
        # answered.
        out[f"{name}|MZ Slope"] = np.nan if pooled else slope
        out[f"{name}|MZ Intercept"] = np.nan if pooled else intercept
        out[f"{name}|R2"] = r2
        out[f"{name}|n"] = float(len(_pair(f, r)[0]))
    return pd.Series(out)


def factor_accuracy(forecast_frame: pd.DataFrame, horizon: int = 1,
                    n_boot: int = N_BOOTSTRAP, rows: pd.Index = None) -> pd.DataFrame:
    """Per factor and pooled: is ``f_hat`` a forecast of the factor's next move?

    One row per factor of the alpha basis plus a ``Pooled`` row, at the given
    horizon (the realized side is the cumulative return over weeks
    ``1..horizon``, see ``forecast_and_realized``):

    ``Corr``          correlation of the forecast with what the factor did.
                      This is the number to read first: for a factor-timing
                      signal it is the whole claim.
    ``Corr SE``       its block-bootstrap standard error, so ``Corr`` can be
                      compared against zero. ``n_boot=0`` skips the bootstrap
                      and leaves the SE columns out, which is what the cheap
                      in-run summary does.
    ``Hit``           share of the weeks the sign was right, zeros excluded.
    ``MZ Slope`` /
    ``MZ Intercept``  the Mincer-Zarnowitz regression of realized on forecast.
    ``R2``            that regression's, i.e. ``Corr^2``.
    ``n``             rebalance rows behind the number.

    ``rows`` restricts the sample to a subset of the index (a VIX bucket, a
    calendar half) before anything is computed.
    """
    f_hat_frame, realized_frame = forecast_and_realized(forecast_frame, horizon)
    if rows is not None:
        f_hat_frame, realized_frame = f_hat_frame.loc[rows], realized_frame.loc[rows]

    names = list(f_hat_frame.columns)
    f_hat = f_hat_frame.to_numpy(dtype=float)
    realized = realized_frame.to_numpy(dtype=float)
    if len(f_hat) == 0:
        return pd.DataFrame()

    point = _accuracy_stats(f_hat, realized, names)
    table = point.rename_axis("key").reset_index()
    table[["Factor", "Stat"]] = table["key"].str.split("|", expand=True)
    table = table.pivot(index="Factor", columns="Stat", values=0)

    if n_boot:
        block = rows_per_block(f_hat_frame.index)
        errors = block_bootstrap_se(
            lambda draw: _accuracy_stats(f_hat[draw], realized[draw], names),
            len(f_hat), block, n_boot=n_boot)
        errors = errors.rename_axis("key").reset_index()
        errors[["Factor", "Stat"]] = errors["key"].str.split("|", expand=True)
        errors = errors.pivot(index="Factor", columns="Stat", values=0)
        for stat in ("Corr", "Hit", "MZ Slope"):
            table[f"{stat} SE"] = errors[stat]

    order = [name for name in names] + ["Pooled"]
    columns = ["Corr", "Corr SE", "Hit", "Hit SE", "MZ Slope", "MZ Slope SE",
               "MZ Intercept", "R2", "n"]
    table = table.reindex(index=order, columns=[c for c in columns if c in table])
    table["n"] = table["n"].fillna(0).astype(int)
    table.index.name = "Factor"
    return table


def rebalances_per_year(index: pd.DatetimeIndex) -> float:
    """How many rebalances a year this frame's spacing implies.

    The annualisation factor for anything measured once per rebalance row: a
    biweekly strategy compounds 26 of them a year, not 52. Read off the median
    gap between rows for the same reason ``rows_per_block`` is, so the number
    cannot disagree with the file it describes.
    """
    if len(index) < 2:
        return float(WEEKLY_FREQ)
    spacing_days = float(np.median(np.diff(index.values).astype("timedelta64[D]")
                                   .astype(float)))
    return float(WEEKLY_FREQ) / max(spacing_days / 7.0, 1.0)


def premium_accuracy(forecast_frame: pd.DataFrame, horizon: int = 1,
                     n_boot: int = N_BOOTSTRAP, rows: pd.Index = None) -> pd.DataFrame:
    """Did the factors the model expected to pay actually pay? Levels, not timing.

    The yardstick for a forecast that is a *premium*: a number per factor that
    hardly changes between rebalances. ``factor_accuracy`` asks whether ``f_hat``
    moved with the factor and gets ~0/0 here, because there is almost no
    movement to correlate. This asks the question a premium makes: compare the
    average forecast against the average realization, factor by factor, and then
    across factors.

    One row per factor, plus a ``Pooled`` row:

    ``Forecast``   mean ``f_hat`` over the rows — a weekly expected return.
    ``Realized``   mean realized return over the same rows, divided by
                   ``horizon`` so it too is weekly and the two are comparable.
    ``NW t``       t-statistic of that realized mean against zero, on a
                   Newey-West standard error. The rows overlap whenever
                   ``horizon`` exceeds the rebalance spacing, which is exactly
                   the serial dependence Newey-West is there for.
    ``Sign``       1 when forecast and realization agree in sign, 0 when they
                   do not, NaN when either is zero or missing. A factor with no
                   forecast — the market under ``include_market: false``, the
                   residual PCs — is NaN here by construction.
    ``Sharpe``     annualised Sharpe of the realized factor itself, which is
                   the size of the prize: a premium can be real and still be
                   too small to be worth the turnover.
    ``n``          rows behind the number.

    And on the ``Pooled`` row, over the factors that carry a non-zero forecast:

    ``Cross-factor Corr``  correlation between the K forecast levels and the K
                           realized levels. This is the headline: it asks
                           whether the model ranked the *factors* correctly,
                           which is what a premium model claims to do. Factors
                           whose forecast is identically zero are left out —
                           they are not being forecast, and including them
                           would let the model's exclusions decide the number.
    ``Corr SE``            its block-bootstrap standard error, resampling whole
                           blocks of rebalance rows.
    ``Timing IR``          annualised information ratio of ``r_t = sum_k
                           f_hat_{k,t} f_real_{k,t}``: the forecast held as a
                           portfolio in factor space, one unit of each factor
                           per unit of its forecast. The number a premium model
                           would earn if factors were costlessly tradable.
    ``Timing t``           its Newey-West t-statistic — the pre-registered bar
                           is on this, not on the IR.

    ``rows`` restricts the sample first, as in ``factor_accuracy``.
    """
    f_hat_frame, realized_frame = forecast_and_realized(forecast_frame, horizon)
    if rows is not None:
        f_hat_frame, realized_frame = f_hat_frame.loc[rows], realized_frame.loc[rows]
    if len(f_hat_frame) == 0:
        return pd.DataFrame()

    names = list(f_hat_frame.columns)
    f_hat = f_hat_frame.to_numpy(dtype=float)
    # Per week, so the forecast (a weekly premium) and the realization are in
    # the same units whatever the horizon.
    realized = realized_frame.to_numpy(dtype=float) / float(horizon)
    per_year = rebalances_per_year(f_hat_frame.index)

    table = {}
    for j, name in enumerate(names):
        f, r = f_hat[:, j], realized[:, j]
        scored = np.isfinite(r)
        forecast_mean = float(np.nanmean(f)) if np.isfinite(f).any() else np.nan
        realized_mean = float(np.nanmean(r)) if scored.any() else np.nan
        se = newey_west_se(r)
        std = float(np.std(r[scored], ddof=1)) if int(scored.sum()) > 1 else np.nan
        agree = np.nan
        if forecast_mean and np.isfinite(forecast_mean) and np.isfinite(realized_mean):
            agree = float(np.sign(forecast_mean) == np.sign(realized_mean))
        table[name] = {
            "Forecast": forecast_mean,
            "Realized": realized_mean,
            "NW t": (realized_mean / se
                     if se and np.isfinite(se) and se > 0 else np.nan),
            "Sign": agree,
            "Sharpe": (realized_mean / std * np.sqrt(per_year)
                       if std and np.isfinite(std) and std > 0 else np.nan),
            "n": int(scored.sum()),
        }

    # The factors that are actually being forecast. An identically zero column
    # is an exclusion, not a prediction of zero.
    active = [j for j in range(len(names))
              if np.isfinite(f_hat[:, j]).any()
              and not np.allclose(np.nan_to_num(f_hat[:, j]), 0.0)]

    def cross_factor_corr(draw) -> pd.Series:
        block_f = f_hat[draw][:, active]
        block_r = realized[draw][:, active]
        return pd.Series({"Cross-factor Corr": correlation(
            np.nanmean(block_f, axis=0), np.nanmean(block_r, axis=0))})

    pooled = {"n": int(np.isfinite(realized).any(axis=1).sum())}
    if len(active) >= 3:
        pooled["Cross-factor Corr"] = float(
            cross_factor_corr(np.arange(len(f_hat)))["Cross-factor Corr"])
        if n_boot:
            errors = block_bootstrap_se(cross_factor_corr, len(f_hat),
                                        rows_per_block(f_hat_frame.index),
                                        n_boot=n_boot)
            pooled["Corr SE"] = float(errors["Cross-factor Corr"])

    # The forecast held as a factor-space portfolio. A row with no realization
    # at all (the last few rebalances) is dropped rather than counted as zero.
    payoff = np.nansum(np.nan_to_num(f_hat) * np.nan_to_num(realized), axis=1)
    payoff = pd.Series(payoff, index=f_hat_frame.index)[
        np.isfinite(realized).any(axis=1)].dropna()
    if len(payoff) >= 3:
        mean, std = float(payoff.mean()), float(payoff.std(ddof=1))
        se = newey_west_se(payoff.to_numpy())
        pooled["Timing IR"] = mean / std * np.sqrt(per_year) if std > 0 else np.nan
        pooled["Timing t"] = (mean / se if se and np.isfinite(se) and se > 0
                              else np.nan)
    table["Pooled"] = pooled

    out = pd.DataFrame(table).T
    columns = ["Forecast", "Realized", "NW t", "Sign", "Sharpe",
               "Cross-factor Corr", "Corr SE", "Timing IR", "Timing t", "n"]
    out = out.reindex(index=names + ["Pooled"],
                      columns=[c for c in columns if c in out.columns])
    out["n"] = out["n"].fillna(0).astype(int)
    out.index.name = "Factor"
    return out


# ---------------------------------------------------------------------------
# 2. Information coefficient
# ---------------------------------------------------------------------------

def forward_returns(weekly_returns: pd.DataFrame, dates, horizon: int) -> pd.DataFrame:
    """Cumulative asset returns over the ``horizon`` weeks after each date.

    ``(len(dates), N)``, compounded — ``prod(1 + r) - 1`` over the weeks
    strictly after the rebalance date, which is what a position opened at that
    date and held would have earned. A date without a full ``horizon`` weeks
    left in the sample gets a row of NaN rather than a short window, so the
    horizons are comparable to each other.

    The factor side of the same question sums instead of compounding, for the
    reason ``forecast_and_realized`` gives: a factor return is a projection,
    and projections add.
    """
    index = weekly_returns.index
    rows = {}
    for date in dates:
        start = index.searchsorted(date, side="right")
        if start + horizon > len(index):
            continue
        window = weekly_returns.iloc[start:start + horizon]
        rows[date] = (1.0 + window).prod(axis=0) - 1.0
    frame = pd.DataFrame(rows).T.reindex(index=pd.DatetimeIndex(dates))
    frame.index.name = "date"
    return frame


def ic_series(mu: pd.DataFrame, realized: pd.DataFrame,
              method: str = "spearman") -> pd.Series:
    """One information coefficient per rebalance date.

    The cross-sectional correlation, across the names that were active that
    step, between the mu the optimizer was handed and what those names went on
    to return. Spearman by default — the optimizer acts on the *ranking*, and a
    rank correlation is not hostage to the handful of names whose realized
    return was a takeover — with ``method="pearson"`` for the linear version,
    which is the one the fundamental law's algebra actually assumes.

    ``mu`` is NaN for a name that was not active at that step, which is how the
    active sub-universe reaches this function; a step with fewer than three
    scored names gives NaN.
    """
    shared = mu.index.intersection(realized.index)
    values = {}
    for date in shared:
        values[date] = correlation(mu.loc[date].to_numpy(dtype=float),
                                   realized.loc[date].reindex(mu.columns)
                                   .to_numpy(dtype=float), method=method)
    return pd.Series(values, dtype=float).sort_index().rename("ic")


def ic_summary(ic: pd.Series, lags: int = NEWEY_WEST_LAGS) -> pd.Series:
    """The six numbers that describe an IC series.

    ``IC``       its mean — the per-rebalance information coefficient.
    ``IC Std``   its standard deviation across rebalances.
    ``ICIR``     ``IC / IC Std``, the information ratio *of the IC itself*: how
                 reliably the signal ranks the cross-section, per rebalance and
                 not annualised. Multiply by ``sqrt(rebalances per year)`` for
                 the annual figure, which is what the fundamental law's ``IR``
                 is; that conversion is done in ``grinold_kahn`` where the
                 breadth assumption is stated alongside it.
    ``t-stat``   the mean over its Newey-West standard error at ``lags``
                 rebalances. This, not ICIR, is the "is it different from
                 zero" number: a signal can have a respectable ICIR over 300
                 rebalances and still fail here if its IC is strongly
                 autocorrelated.
    ``Hit %``    share of rebalances with a positive IC.
    ``n``        rebalances with a defined IC.
    """
    clean = ic.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3:
        return pd.Series({"IC": np.nan, "IC Std": np.nan, "ICIR": np.nan,
                          "t-stat": np.nan, "Hit %": np.nan, "n": int(len(clean))})
    mean, std = float(clean.mean()), float(clean.std())
    se = newey_west_se(clean.to_numpy(), lags)
    return pd.Series({
        "IC": mean,
        "IC Std": std,
        "ICIR": mean / std if std > 0 else np.nan,
        "t-stat": mean / se if se and np.isfinite(se) and se > 0 else np.nan,
        "Hit %": float((clean > 0).mean()) * 100,
        "n": int(len(clean)),
    })


# ---------------------------------------------------------------------------
# 3. Transfer coefficient
# ---------------------------------------------------------------------------

def tc_series(mu: pd.DataFrame, sigma: pd.DataFrame,
              weights: pd.DataFrame) -> pd.Series:
    """One transfer coefficient per rebalance date (Clarke, de Silva & Thorley 2002).

    The unconstrained mean-variance book on a diagonal risk model is
    ``w_i ∝ mu_i / sigma_i^2``. Write that as ``w_i sigma_i ∝ mu_i / sigma_i``
    and the statement becomes a correlation between two vectors that are both
    in "risk-adjusted" units, which is exactly the transfer coefficient:

        TC_t = corr_i( mu_i / sigma_i ,  w_i sigma_i )

    It is 1 for the unconstrained solution by construction, and every
    constraint the optimizer carries — position bounds, the gross exposure cap,
    the turnover limit, the tax-aware sell penalty, the l2 term — can only
    lower it. That is what makes it the implementation half of the diagnosis:
    with a positive IC and a TC of 0.1, ninety percent of the signal never
    reached the book.

    These are **total** weights, which is the same as active weights against a
    cash benchmark — and the mean-variance problem the optimizer solves names
    no benchmark either, so they are the object the identity above is about.
    Measuring against some other benchmark would subtract its weights first and
    give a different number: ``w_i sigma_i`` is not invariant to shifting
    ``w_i``, because ``sigma_i`` varies across names.

    One consequence worth knowing before reading a number off this: a book that
    ignores mu entirely does *not* score zero. Equal weight gives
    ``corr(mu_i/sigma_i, sigma_i)``, whatever the relationship between the
    forecast and volatility happens to be. 1 is the value the measure pins
    down, and TC is to be read against it.

    ``sigma`` is ``sqrt(diag(Sigma_t))`` *after* an adaptive controller's
    corrections — the volatility the optimizer actually priced mu against,
    which is the only one the identity above holds for. Names that were not
    active that step are NaN in ``mu`` and drop out; a step whose mu is
    identically zero (``risk_only``) has no ranking to transfer and gives NaN.
    """
    shared = mu.index.intersection(sigma.index).intersection(weights.index)
    values = {}
    for date in shared:
        mu_row = mu.loc[date].to_numpy(dtype=float)
        sigma_row = sigma.loc[date].to_numpy(dtype=float)
        w_row = weights.loc[date].reindex(mu.columns).to_numpy(dtype=float)
        live = np.isfinite(mu_row) & np.isfinite(sigma_row) & (sigma_row > 0)
        if live.sum() < 3:
            continue
        values[date] = correlation(mu_row[live] / sigma_row[live],
                                   np.nan_to_num(w_row[live]) * sigma_row[live])
    return pd.Series(values, dtype=float).sort_index().rename("tc")


def raw_weight_correlation(mu: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """``corr_i(mu_i, w_i)`` per date — the transfer coefficient without the risk scaling.

    Reported beside ``tc_series`` because the two answer slightly different
    questions and can disagree: this one asks whether the book tilts toward the
    names mu likes, the transfer coefficient proper asks whether it tilts by
    the amount a mean-variance optimizer would have chosen. A book that is
    correctly ranked but uniformly capped at the position limit scores well
    here and poorly there, which is the signature of a binding constraint
    rather than a lost signal.
    """
    shared = mu.index.intersection(weights.index)
    values = {}
    for date in shared:
        mu_row = mu.loc[date].to_numpy(dtype=float)
        w_row = weights.loc[date].reindex(mu.columns).to_numpy(dtype=float)
        live = np.isfinite(mu_row)
        if live.sum() < 3:
            continue
        values[date] = correlation(mu_row[live], np.nan_to_num(w_row[live]))
    return pd.Series(values, dtype=float).sort_index().rename("corr_mu_w")


# ---------------------------------------------------------------------------
# The fundamental law
# ---------------------------------------------------------------------------

def grinold_kahn(ic: float, tc: float, n_names: float, n_factors: int,
                 rebalance_freq: int, realized_ir: float = np.nan) -> pd.DataFrame:
    """The ``IR ≈ IC × sqrt(BR) × TC`` decomposition, under two breadth assumptions.

    Grinold & Kahn's fundamental law (2000), extended by Clarke, de Silva &
    Thorley (2002) with the transfer coefficient: an annual information ratio
    is the per-bet information coefficient, times the square root of the number
    of independent bets a year, times the share of the signal that survives
    portfolio construction.

    **The breadth assumption is the weak part, and it is why there are two
    rows.** The textbook count is ``BR = N × (rebalances per year)``: every
    active name at every rebalance is an independent bet. That is the first
    row, and for the signal here it is close to nonsense. This alpha is a
    *factor-timing* signal: mu is ``L f_hat`` with ten factors, so however many
    hundred names the book holds, the model has made exactly ten distinct
    forecasts. The names are ten linear combinations wearing several hundred
    disguises, and counting them as independent bets inflates ``sqrt(BR)`` by
    ``sqrt(N / K)`` — a factor of seven or so at N ≈ 500, K = 10. The second
    row therefore sets ``BR = K × (rebalances per year)``, which is the honest
    upper bound for a model with K forecasts, and is itself generous: the PCA
    factors are orthogonal *in the window they were fitted on*, and their
    forecasts come from one filter driven by a handful of macro series, so the
    truly independent count is smaller again.

    Neither row is a prediction to be trusted on its level — the law assumes
    the IC is constant across bets and the bets independent, and neither holds
    here. What the table is for is the *ratio* of realized to predicted. A
    realized IR far below the names-breadth prediction and near the
    factors-breadth one is the signature of a factor bet, not a stock-picking
    one. A realized IR below both says the signal is not reaching the book
    even after breadth is counted honestly, which is a TC story. A realized IR
    above both says the return came from somewhere this decomposition does not
    model — the risk model, or luck.

    ``ic`` is the *per-rebalance* mean IC and ``tc`` the mean transfer
    coefficient; ``rebalance_freq`` is in weeks, so rebalances per year is
    ``52 / rebalance_freq``. ``n_factors`` of zero or None is a strategy that
    does not forecast in factor space at all (``risk_only``), and then only the names
    row is reported — there are no factors to count.
    """
    per_year = WEEKLY_FREQ / rebalance_freq
    assumptions = [("Breadth = active names", n_names * per_year)]
    if n_factors:
        assumptions.append(("Breadth = alpha factors", n_factors * per_year))

    rows = {}
    for label, breadth in assumptions:
        predicted = ic * np.sqrt(breadth) * tc
        rows[label] = pd.Series({
            "BR": breadth,
            "sqrt(BR)": np.sqrt(breadth),
            "IC": ic,
            "TC": tc,
            "Predicted IR": predicted,
            "Realized IR": realized_ir,
            "Realized / Predicted": (realized_ir / predicted
                                     if np.isfinite(predicted) and predicted != 0
                                     else np.nan),
        })
    table = pd.DataFrame(rows).T
    table.index.name = "Assumption"
    return table


# ---------------------------------------------------------------------------
# Conditioning: VIX buckets, calendar halves, selection/holdout
# ---------------------------------------------------------------------------

def vix_ratio(dates, weekly_index: pd.DatetimeIndex, vix: pd.Series,
              window_weeks: int = VIX_WINDOW_WEEKS) -> pd.Series:
    """``VIX_t / median(VIX over the trailing window)`` at each rebalance date.

    The same rule as ``VixScaledFactorCov.ratio`` and
    ``scripts/vix_gamma_fit.vix_ratios``: the window is the ``window_weeks``
    weekly dates ending at the rebalance date, the median runs over the daily
    quotes spanning it, and the numerator is the last quote on or before the
    date. Using the ratio rather than the level is what makes a bucket mean the
    same thing in 2013 and in 2022 — the VIX's own level drifts, its ratio to
    its recent median does not.
    """
    out = {}
    for date in pd.DatetimeIndex(dates):
        if date not in weekly_index:
            history = vix.loc[:date]
        else:
            loc = weekly_index.get_loc(date)
            start = weekly_index[max(0, loc - window_weeks + 1)]
            history = vix.loc[start:date]
            if len(history) == 0:
                history = vix.loc[:date]
        if len(history) == 0:
            continue
        median, latest = float(history.median()), float(history.iloc[-1])
        if median > 0 and np.isfinite(latest):
            out[date] = latest / median
    return pd.Series(out, dtype=float).reindex(pd.DatetimeIndex(dates))


def vix_bucket_masks(ratio: pd.Series) -> dict:
    """``{label: boolean Series}`` — quintiles of the VIX ratio plus the top decile.

    The convention ``scripts/vix_gamma_fit.bucket_bias`` established: five
    equal-count buckets cut at the ratio's own quantiles, named ``Q1 (calm)``
    through ``Q5 (stress)``, and an overlapping ``Top decile`` that is the
    worst tenth — deliberately overlapping Q5, because the tail is where a
    signal most often stops working and a fifth of the sample is too coarse to
    see it.
    """
    clean = ratio.dropna()
    if len(clean) < 10:
        return {}
    edges = np.quantile(clean.to_numpy(), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    edges[0] -= 1e-9
    names = ["Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)"]
    labels = pd.cut(ratio, bins=edges, labels=names)
    masks = {name: (labels == name).reindex(ratio.index).fillna(False)
             for name in names}
    masks["Top decile"] = (ratio >= float(np.quantile(clean.to_numpy(), 0.9))).fillna(False)
    return masks


def calendar_masks(dates) -> dict:
    """``{"pre-2020": ..., "2020+": ...}`` over a date index."""
    index = pd.DatetimeIndex(dates)
    cut = pd.Timestamp(CALENDAR_SPLIT)
    before = pd.Series(index < cut, index=index)
    return {f"pre-{cut.year}": before, f"{cut.year}+": ~before}


def window_masks(dates, holdout_start, horizon: int = 1) -> dict:
    """``{"selection": ..., "holdout": ...}``, or ``{}`` without a holdout date.

    The cut ``pipeline/evaluation.py`` makes, on the forecast date, with one
    purge. A forecast made at ``d`` and scored at ``horizon`` weeks is
    realized on the returns dated ``d + 1 .. d + horizon`` weeks, and when the
    last of those falls on or after ``holdout_start`` that label is holdout
    returns. So a selection date is kept only if ``d + horizon`` weeks is
    before the cut; the dates purged are in neither window. The holdout mask
    is the plain ``d >= holdout_start``, unchanged.
    """
    if not holdout_start:
        return {}
    index = pd.DatetimeIndex(dates)
    cut = pd.Timestamp(holdout_start)
    selection = index + pd.Timedelta(weeks=int(horizon)) < cut
    return {"selection": pd.Series(selection, index=index),
            "holdout": pd.Series(index >= cut, index=index)}


def window_halves(dates, holdout_start, horizon: int = 1) -> dict:
    """``{"selection H1": ..., "selection H2": ...}`` — the selection window, halved.

    The pre-registered bar for a new signal is a t-statistic above 2 in **two
    disjoint halves of the selection window**, so that a result resting on one
    episode is visible as one. ``Calendar``'s 2020 split cannot serve: with a
    2023 holdout the ``2020+`` half straddles the cut, so "both calendar
    halves" would be partly a statement about the holdout — which is the one
    sample a pre-registered bar may not be tuned on.

    The halves split ``window_masks``' selection, so they carry the same
    purge: no date whose ``horizon``-week label reaches the holdout. The cut
    is at the *midpoint by count* of the selection rows rather than at a
    calendar midpoint, so the two halves carry the same number of rebalances
    and their t-statistics are comparable. ``{}`` without a holdout date, or
    with fewer than six selection rows to split.
    """
    if not holdout_start:
        return {}
    in_selection = window_masks(dates, holdout_start, horizon)["selection"]
    selection = in_selection.index[in_selection.to_numpy()]
    if len(selection) < 6:
        return {}
    cut = selection[len(selection) // 2]
    return {"selection H1": in_selection & (in_selection.index < cut),
            "selection H2": in_selection & (in_selection.index >= cut)}


def group_masks(dates, macro=None, weekly_index=None, holdout_start=None,
                horizon: int = 1) -> dict:
    """``{dimension: {label: mask}}`` — every conditioning cut, in one place.

    ``VIX`` is present only when a ``vix`` column and a weekly index were
    passed; ``Window`` and ``Window halves`` only when the spec set
    ``evaluation.holdout_start``. ``Calendar`` is always there. ``horizon``
    is the horizon the groups will be scored at, which the selection window
    needs for its purge (``window_masks``).
    """
    groups = {}
    if macro is not None and weekly_index is not None and "vix" in macro.columns:
        ratio = vix_ratio(dates, weekly_index, macro["vix"].dropna())
        masks = vix_bucket_masks(ratio)
        if masks:
            groups["VIX"] = masks
    groups["Calendar"] = calendar_masks(dates)
    windows = window_masks(dates, holdout_start, horizon)
    if windows:
        groups["Window"] = windows
    halves = window_halves(dates, holdout_start, horizon)
    if halves:
        groups["Window halves"] = halves
    return groups


# ---------------------------------------------------------------------------
# Assembling one strategy's tables
# ---------------------------------------------------------------------------

def by_horizon(signals: dict, weekly_returns: pd.DataFrame,
               horizons=HORIZONS) -> pd.DataFrame:
    """Pooled factor correlation and the IC, at each horizon — the decay table.

    One row per horizon ``h``, scoring the *same* forecast against a longer and
    longer realization: the pooled factor correlation against the cumulative
    factor return of weeks ``1..h``, and the information coefficient against
    the compounded asset return over the same weeks. A signal built for a
    one-week horizon and held for two should peak at ``h = 2``; one that peaks
    at ``h = 1`` and decays is being held too long, and one that rises through
    ``h = 8`` is a slower signal than the rebalance cadence assumes.

    The factor columns are absent for a strategy with no factor forecast; the
    IC columns are absent for one with no mu.
    """
    rows = {}
    for h in horizons:
        row = {}
        if signals.get("factor_forecast") is not None:
            table = factor_accuracy(signals["factor_forecast"], horizon=h, n_boot=0)
            if not table.empty:
                row["Factor Corr"] = table.loc["Pooled", "Corr"]
                row["Factor Hit"] = table.loc["Pooled", "Hit"]
        if signals.get("mu") is not None:
            mu = signals["mu"]
            realized = forward_returns(weekly_returns, mu.index, h)
            row.update(ic_summary(ic_series(mu, realized))
                       [["IC", "ICIR", "t-stat", "n"]].to_dict())
        rows[h] = pd.Series(row)
    table = pd.DataFrame(rows).T
    table.index.name = "Horizon (weeks)"
    if "n" in table.columns:
        table["n"] = table["n"].fillna(0).astype(int)
    return table


def by_group(signals: dict, weekly_returns: pd.DataFrame, groups: dict,
             horizon: int = 1) -> pd.DataFrame:
    """The three measurements again, conditioned — one row per group of every cut.

    ``groups`` is ``group_masks``'s output. The columns are the pooled factor
    correlation, the IC and its t-statistic, and the mean transfer coefficient,
    all restricted to the rebalance dates in that group. ``Dimension`` says
    which cut a row belongs to, so the frame carries VIX buckets, calendar
    halves and evaluation windows at once without their labels colliding.

    A group is scored only where it has rows; a bucket with fewer than three
    scored rebalances gives NaN rather than a number built on two points.
    """
    mu, sigma = signals.get("mu"), signals.get("sigma")
    weights, forecast = signals.get("weights"), signals.get("factor_forecast")

    realized = (forward_returns(weekly_returns, mu.index, horizon)
                if mu is not None else None)
    ic_all = ic_series(mu, realized) if mu is not None else None
    tc_all = (tc_series(mu, sigma, weights)
              if mu is not None and sigma is not None and weights is not None else None)

    rows = {}
    for dimension, masks in groups.items():
        for label, mask in masks.items():
            dates = pd.DatetimeIndex(mask.index[mask.to_numpy(dtype=bool)])
            row = {"Dimension": dimension, "n": 0}
            if forecast is not None:
                keep = forecast.index.intersection(dates)
                table = (factor_accuracy(forecast, horizon=horizon, n_boot=0, rows=keep)
                         if len(keep) >= 3 else pd.DataFrame())
                if not table.empty:
                    row["Factor Corr"] = table.loc["Pooled", "Corr"]
            if ic_all is not None:
                window = ic_all.reindex(ic_all.index.intersection(dates)).dropna()
                summary = ic_summary(window)
                row.update({"IC": summary["IC"], "IC t-stat": summary["t-stat"]})
                row["n"] = int(summary["n"])
            if tc_all is not None:
                window = tc_all.reindex(tc_all.index.intersection(dates)).dropna()
                row["TC"] = float(window.mean()) if len(window) >= 3 else np.nan
            rows[label] = pd.Series(row)

    table = pd.DataFrame(rows).T
    table.index.name = "Group"
    columns = [c for c in ("Dimension", "Factor Corr", "IC", "IC t-stat", "TC", "n")
               if c in table.columns]
    return table[columns]


def headline(signals: dict, weekly_returns: pd.DataFrame, rebalance_freq: int,
             realized_ir: float = np.nan) -> pd.Series:
    """The one-row summary of a strategy's signal: IC, ICIR, TC and the law's inputs.

    The horizon is the *holding* horizon — ``rebalance_freq`` weeks — because
    that is the period the forecast is actually asked to be right about: a
    biweekly strategy's mu is a claim about the next fortnight, not the next
    week. ``Factor Corr`` is the pooled one at the same horizon.

    ``Breadth`` counts the mean number of active names per rebalance, which is
    what the names-breadth row of ``grinold_kahn`` uses; ``K`` is the number of
    factors the alpha basis forecasts, which is what the other row uses.
    """
    mu = signals.get("mu")
    out = {}
    horizon = max(1, int(rebalance_freq))

    if mu is not None:
        realized = forward_returns(weekly_returns, mu.index, horizon)
        out.update(ic_summary(ic_series(mu, realized)).to_dict())
        out["IC Pearson"] = float(ic_series(mu, realized, method="pearson").mean())
        out["Breadth"] = float(mu.notna().sum(axis=1).mean())

    if signals.get("sigma") is not None and signals.get("weights") is not None:
        tc = tc_series(mu, signals["sigma"], signals["weights"])
        out["TC"] = float(tc.mean()) if len(tc.dropna()) else np.nan
        out["TC Std"] = float(tc.std()) if len(tc.dropna()) > 1 else np.nan
        out["Corr(mu, w)"] = float(raw_weight_correlation(mu, signals["weights"]).mean())

    forecast = signals.get("factor_forecast")
    if forecast is not None:
        table = factor_accuracy(forecast, horizon=horizon, n_boot=0)
        if not table.empty:
            out["Factor Corr"] = table.loc["Pooled", "Corr"]
            out["Factor Hit"] = table.loc["Pooled", "Hit"]
            out["K"] = int(len(table) - 1)

    out["Horizon"] = horizon
    out["Realized IR"] = realized_ir
    return pd.Series(out)


def alpha_metrics_table(bt_dirs: dict, weekly_returns: pd.DataFrame,
                        rebalance_freq_by_strategy: dict) -> pd.DataFrame:
    """``IC`` / ``ICIR`` / ``TC`` per strategy — the compact table the runner prints.

    ``bt_dirs`` maps a strategy label to its ``backtest/`` directory. A strategy
    that wrote no ``mu.parquet`` is left out entirely rather than given a row of
    NaN, so the table is empty for an experiment run before these files existed
    and the runner prints nothing. So is one whose mu carries no cross-sectional
    information at all — ``risk_only``'s mu is identically zero, which has no
    ranking to score and no ranking to transfer, and a row of NaN would say
    that less clearly than its absence does.

    Deliberately cheap: the IC at the holding horizon and the mean transfer
    coefficient, no bootstrap and no conditioning. The full set is
    ``scripts/alpha_signal.py``.
    """
    rows = {}
    for label, bt_dir in bt_dirs.items():
        signals = load_signals(bt_dir)
        if signals.get("mu") is None:
            continue
        summary = headline(signals, weekly_returns,
                           rebalance_freq_by_strategy.get(label, 1))
        rows[label] = summary.reindex(["IC", "ICIR", "t-stat", "TC", "Factor Corr"])
    table = pd.DataFrame(rows).T.dropna(how="all")
    table.index.name = "Strategy"
    return table
