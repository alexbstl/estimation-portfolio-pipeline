#!/usr/bin/env python
"""Which groups of stocks co-move inside the characteristic model's residual?

``scripts/residual_structure.py`` established *that* the residual covariance is
not diagonal, and ``residual_selection.py`` established that the excess is not
diffuse: the mean off-diagonal residual correlation over the whole universe is
exactly 0, there is no spectral gap, and yet

    ratio(w) = w' Cov(e) w / w' diag(Cov(e)) w

runs at 0.88 for a random long-only basket (sector-mean removal makes the
average within-sector pair slightly negative), 1.12 for a random basket drawn
from the lowest-residual-variance quintile, 1.20 for the actual LO minvar
weights, and 1.91 for the deployed alpha book, which beats its own random null
in 94% of windows. An excess that a random basket of the same size does not
reproduce, in a residual whose *average* pair is uncorrelated, is factor-like:
some identifiable group of names co-moves, and the model has no column for it.

This script finds those groups, names them, and asks whether a named
characteristic column would remove them. Four stages, all on the stage-1
characteristic residual ``e`` (before the k = 5 residual PCA), all in-sample on
the window the model was fitted on -- the question is structural, not
predictive.

**Stage 1 -- basket scan.** ``ratio`` above, evaluated with equal weights over
every basket in a dictionary: each GICS sub-industry with at least
``MIN_INDUSTRY`` live names, each quintile of each of the four standardized
styles, each sector x volatility-tercile cell with at least ``MIN_CELL`` names,
and "the corner" -- the lowest quintile of in-window residual variance, the
pool ``residual_selection.py``'s null (c) drew from. Each basket is scored
against ``N_BOOT`` random equal-weight baskets of the *same size* drawn from
the same live names, which is the null that already absorbs the -0.88 sector
artefact. A basket is flagged when its excess over the null mean clears
``EXCESS_FLAG`` in more than half the windows it exists in.

Stage 1 also runs the Barra route directly: the plain mean pairwise residual
correlation inside each sub-industry, against two baselines -- other pairs in
the same GICS *sector* (the right null, since the sector factor is already in
the model and its removal pushes every within-sector pair negative) and pairs
across sectors -- with a z-score built on the noise standard deviation
``(1/sqrt(T-1)) / sqrt(n_pairs)``. That z treats the pairs as independent,
which they are not, so it is a ranking device and an upper bound on
significance, not a test.

**Stage 2 -- discovery.** For the corner and the flagged baskets: the residual
sub-panel restricted to the basket, standardized; its leading eigenvalue as a
share of the sub-panel's n, against that sub-panel's own Marchenko-Pastur edge
``(1 + sqrt(n/T))^2 / n``; and how often it clears it. Then the leading
eigenvector is named from both ends:

  (a) its factor return -- the weekly PC1 series -- correlated with weekly
      changes of the macro series (10y, 2y, the 10y-2y slope, VIX, HY OAS,
      IG OAS, the dollar), with SPY's weekly return, and with the model's own
      market factor return, plus the R^2 of a joint regression on all of them;
  (b) its loadings across the basket's names, regressed on candidate exposures
      -- the volatility style and its square, beta and its square, momentum,
      reversal, and sector dummies within the basket -- reported as each
      candidate's own R^2 and the full model's.

PC1's sign is arbitrary per window, so each window's eigenvector is aligned to
the previous window's on the names they share before anything is correlated;
without that the per-window correlations would cancel when summarised.

**Stage 3 -- in-script confirmation.** The candidates from stage 2 are turned
into real characteristic columns and the model's own stage-1 regression is
re-run with them. Each candidate is standardized, winsorized, orthogonalized
against the sector dummies and the existing styles and rescaled -- exactly
``characteristics.process_styles``, the pipeline's own function -- appended to
X, and the date's constrained weighted cross-sectional regression
(``characteristic_panel._date_solver``, the pipeline's own solver and sector
restriction) re-run to give ``e'``. Then stage 1's ratios again, on ``e'``:

    a candidate works if the corner's and the flagged baskets' ratios fall
    toward the random baseline (0.88) and minvar's and alpha's fall with them,
    *without* the random baseline itself moving -- a column that lowers
    everything equally has only rescaled the residual.

Also reported per candidate: how much of the k = 5 residual PCA block's
variance it absorbs (the top-5 share of the residual trace, on ``e`` and on
``e'``), and its own fitted factor return's weekly volatility and correlation
with the market factor -- a candidate whose factor return is the market again
is not a new column, it is a re-weighting of one the model already has.

The candidates (``CANDIDATES``) are fixed in this script rather than read from
stage 2, because stage 2's answer is known to be one of them and a script that
picks its own regressors from its own diagnostics is not a confirmation:

    vol2        the square of the standardized volatility style -- a convex
                low-vol effect: both tails of the volatility cross-section
                loading the same way, which a linear style column cannot
    lowvol      a 0/1 dummy for the bottom quintile of the volatility style --
                the corner as a membership rather than a curvature
    rate_beta   each stock's 52-week regression slope on weekly changes in the
                10-year Treasury yield
    vix_beta    the same on weekly changes in log VIX
    subind      a dummy block for the sub-industries stage 1 flags (up to
                ``MAX_SUBIND_COLUMNS``), the Barra industry model in miniature

**This script is the discovery that produced the 2026-09-19 defaults**, and it
was written against the model as it stood before them: four styles, no
sub-industry block. Two of its candidates -- ``rate_beta`` and ``subind`` -- are
now *in* the default model, so with no flags it re-measures a base residual that
already contains them and those two candidates only add a collinear copy of a
column that is already there. Run that way it answers the question now worth
asking: what is still clustered once the defaults are in (5 of 38
sub-industries, against 30 before). To reproduce the numbers the README and
``FactorModelSpec`` quote, ask for the model they were measured on::

    python scripts/residual_clusters.py --no-industries \
        --styles beta,momentum,reversal,volatility

**Stage 4 -- unsupervised.** A varimax rotation of the above-MP-edge
eigenvectors of the whole-universe residual correlation, with each rotated
factor's top names by |loading| tabulated by sub-industry and by mean style
exposure. It is the check that stages 1-3 did not simply fail to guess: a
rotated factor whose top names concentrate in a few sub-industries or in one
style quintile is a group the basket dictionary should have contained.

Usage::

    python scripts/residual_clusters.py
    python scripts/residual_clusters.py --every 1 --out residual_clusters.txt

The walk-forward, the spec, the cached per-date panels and the saved portfolio
weights all come from ``scripts/residual_structure.py``, imported as a module
(``rs``) rather than copied. Unlike that script this one never calls
``fit_window``: nothing here uses D, F or B -- every quantity is a function of
the residual panel and the window-end exposures -- so the GARCH refit schedule,
which is the expensive half of the estimator, is skipped entirely and only the
factor model is fitted per window.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import residual_structure as rs                                   # noqa: E402
from pipeline.estimation import characteristic_panel as cp        # noqa: E402
from pipeline.estimation import characteristics as ch             # noqa: E402

RNG_SEED = 0
N_BOOT = 200                # random baskets per basket per window
MIN_INDUSTRY = 5            # live names a sub-industry needs to be a basket
MIN_CELL = 8                # live names a sector x vol-tercile cell needs
EXCESS_FLAG = 0.15          # ratio - null_mean that counts as an excess
FLAG_FRACTION = 0.5         # ...in more than this share of the windows it exists in
MIN_PRESENCE = 0.25         # a basket is only scored if it exists in this share of windows
MAX_DISCOVERY = 8           # flagged baskets carried into stage 2 (plus the corner)
MAX_SUBIND_COLUMNS = 12     # sub-industry dummies the `subind` candidate may add
TOP_NAMES = 15              # names listed per rotated factor in stage 4
MATERIALITY = 1e-4          # |w| at or above this is a held name (residual_selection.py)
ANNUALISE = np.sqrt(52) * 100
DEAD_COLUMN = 1e-8          # a candidate column flatter than this is dropped at that date

CORNER = "corner(resid-var q1)"
# Fallback style list for the X_T slices below. What they actually index into
# is the model *as configured*, which ``setup`` puts in ``ctx["styles"]`` and
# every call site passes through; this is only what a caller that built no
# context would get.
STYLES = list(ch.DEFAULT_STYLES)

# Macro series for stage 2(a), as (column, transform). "diff" is the weekly
# change in the quoted level (yields and spreads are already in percentage
# points, so a difference is the natural unit); "dlog" the weekly log change
# (VIX and the dollar index are levels whose moves are proportional).
MACRO_SERIES = [
    ("treasury_10y", "diff"), ("treasury_2y", "diff"),
    ("term_spread_10y2y", "diff"), ("vix", "dlog"),
    ("hy_oas", "diff"), ("ig_oas", "diff"), ("usd_index", "dlog"),
]

# Stage 3's candidate columns. ``subind`` is a whole block and is built from
# stage 1's flags; the others are single columns.
CANDIDATES = ["vol2", "lowvol", "rate_beta", "vix_beta", "subind"]


# ---------------------------------------------------------------------------
# Setup: the same objects residual_structure.collect() builds, without the
# GARCH walk-forward
# ---------------------------------------------------------------------------

def setup(spec_path: Path, output_dir: Path, options=None) -> dict:
    """The spec, the data, the prepared factor model and the rebalance calendar.

    Identical to the front half of ``residual_structure.collect`` and of
    ``residual_selection.setup``: the covariance settings and the calendar come
    from the first entry of ``rs.PORTFOLIOS`` ("LO minvar tradable", which is
    the spec's default characteristic model), and the weights from each
    strategy's saved ``oos_weights.parquet``.

    ``prepare_walk_forward`` is still called -- it is what hands the factor
    model the constituents, the benchmark and the on-disk panel cache -- but
    ``fit_window`` never is, so no GARCH is fitted and no D, F or B is built.
    """
    spec = rs.load_spec(spec_path)
    cov_spec, _, bt = rs.resolve_strategy(spec, next(iter(rs.PORTFOLIOS.values())))
    if options is not None:
        cov_spec = rs.apply_model_options(cov_spec, options)
        print(f"  model: {rs.describe_model(cov_spec)}", file=sys.stderr, flush=True)

    data = rs.load_data(output_dir, rs._data_config(spec.data))
    universe = data["universe"]
    weekly_raw = data["weekly_ret"][universe]
    clip = spec.data.max_weekly_return
    weekly = weekly_raw.fillna(0).clip(-clip, clip)
    daily = data["daily_ret"][universe].fillna(0).clip(-clip, clip)
    data = {**data, "max_weekly_return": clip}

    estimator = rs.build_covariance_estimator(cov_spec)
    estimator.prepare_walk_forward(data, cache=rs.fit_cache(output_dir / rs.CACHE_SUBDIR))

    constituents = data["constituents"]
    dates = weekly.index
    model = estimator.factor_model
    return {
        "bt": bt, "data": data, "universe": universe, "weekly_raw": weekly_raw,
        "weekly": weekly, "daily": daily, "dates": dates,
        "model": model, "cov_spec": cov_spec,
        # The model's own style columns, in its own order: the X_T slices in
        # the stages below count on being told which columns they are reading.
        "styles": ch.resolve_styles(cov_spec.factor_model.styles),
        # K_char is the characteristic block alone: the model's whole factor
        # count less the residual PCA factors stacked on it.
        "K_char": model.n_factors - cov_spec.factor_model.n_factors,
        "sector_map": constituents.set_index("ticker")["sector"],
        "industry_map": constituents.set_index("ticker")["industry"],
        "weights": {label: rs.saved_weights(spec, name, output_dir)
                    for label, name in rs.PORTFOLIOS.items()},
        "rebalances": dates[bt.window_weeks + bt.warmup_weeks::bt.rebalance_freq],
    }


def window_pieces(ctx: dict, date):
    """One rebalance date's window, unpacked -> ``(window, win, present, w)``.

    ``present`` is the mask of names this script measures anything on: the
    residual has to vary over the window (``rs.live_columns``, which drops a
    name that was outside every one of the window's cross-sections) *and* the
    name has to be in the window-end cross-section, which is exactly
    ``X_T[:, 0] == 1`` -- the market column. The second condition matters here
    and not in ``residual_structure``: a name absent at the window end has an
    all-zero exposure row, so it would be filed under the ``Unknown`` sector and
    land in the middle quintile of every style, and the baskets are built out of
    those exposures.
    """
    bt, data = ctx["bt"], ctx["data"]
    window = rs.select_window(date, bt, ctx["universe"], ctx["weekly_raw"],
                              ctx["weekly"], ctx["daily"], data.get("hist_constituents"),
                              daily_raw=data["daily_ret"], prices=data["prices"])
    fit = ctx["model"].fit(window.train_weekly)
    win = rs.unpack(fit, window.train_weekly)
    present = rs.live_columns(win) & (win.X_T[:, 0] > 0.5)
    w = {label: frame.reindex(columns=window.active_tickers).loc[date]
                     .fillna(0.0).to_numpy(dtype=float)
         for label, frame in ctx["weights"].items()}
    return window, win, present, w


# ---------------------------------------------------------------------------
# The ratio and its random-basket null
# ---------------------------------------------------------------------------

def ratio_columns(panel: np.ndarray, var_i: np.ndarray, W: np.ndarray) -> np.ndarray:
    """``w' Cov(e) w / w' diag(Cov(e)) w`` for every column ``w`` of ``W``.

    Vectorised over a whole null sample at once (``residual_selection.py``'s
    ``ratio_vec``): ``panel @ W`` is (T, n_draws) and its per-column variance is
    the numerator, while the denominator is one matrix-vector product against
    the per-name variances. The ratio is scale-free in each column, so an
    equal-weight basket can be passed as a 0/1 indicator without dividing by n.
    """
    port = panel @ W
    num = port.var(axis=0, ddof=1)
    den = (W ** 2).T @ var_i
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def basket_ratio(panel: np.ndarray, var_i: np.ndarray, idx: np.ndarray) -> float:
    """The equal-weight ratio of one basket, given as column indices."""
    indicator = np.zeros((panel.shape[1], 1))
    indicator[idx, 0] = 1.0
    return float(ratio_columns(panel, var_i, indicator)[0])


def weight_ratio(panel: np.ndarray, var_i: np.ndarray, w: np.ndarray) -> float:
    """The ratio of an actual portfolio's weight vector."""
    return float(ratio_columns(panel, var_i, w[:, None])[0])


def random_baskets(pool: np.ndarray, size: int, n_boot: int, n_columns: int,
                   rng: np.random.Generator) -> np.ndarray:
    """(N, n_boot) indicators of ``n_boot`` random size-``size`` subsets of ``pool``.

    The subsets are drawn without replacement by ranking one row of uniforms per
    draw and taking the ``size`` smallest, which is a permutation-free way to
    get ``n_boot`` independent samples in one vectorised call -- ``rng.choice``
    in a Python loop is the same draw and about fifty times slower at the
    hundred-odd baskets a window carries.
    """
    picks = np.argsort(rng.random((n_boot, len(pool))), axis=1)[:, :size]
    W = np.zeros((n_columns, n_boot))
    rows = pool[picks]                                   # (n_boot, size)
    W[rows, np.arange(n_boot)[:, None]] = 1.0
    return W


class NullCache:
    """One window's random-basket ratios, memoised by basket size.

    The dictionary holds a hundred-odd baskets but only a few dozen distinct
    sizes, and the null depends on nothing but the size, the pool and the
    window's own residual panel -- so it is drawn once per size.
    """

    def __init__(self, panel, var_i, pool, n_boot, rng):
        self.panel, self.var_i, self.pool = panel, var_i, pool
        self.n_boot, self.rng, self.cache = n_boot, rng, {}

    def __call__(self, size: int) -> np.ndarray:
        if size not in self.cache:
            W = random_baskets(self.pool, size, self.n_boot,
                               self.panel.shape[1], self.rng)
            self.cache[size] = ratio_columns(self.panel, self.var_i, W)
        return self.cache[size]


# ---------------------------------------------------------------------------
# Stage 1: the basket dictionary
# ---------------------------------------------------------------------------

def quantile_bucket(values: np.ndarray, n_buckets: int) -> np.ndarray:
    """Bucket index 0..n_buckets-1 by rank, ties broken by position.

    Rank-based rather than ``np.quantile``-based so that a column with atoms --
    the standardized styles give every name without enough history exactly 0 --
    still splits into buckets of equal size instead of piling onto one cut.
    """
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return np.minimum((order * n_buckets) // len(values), n_buckets - 1)


def basket_dictionary(win, present: np.ndarray, tickers, sectors: pd.Series,
                      industries: pd.Series, styles: list = None) -> dict:
    """``{name: column indices}`` -- every group this script tests, for one window.

    Four families, all restricted to the names in ``present``:

    ``industry:<name>``   a GICS sub-industry with >= MIN_INDUSTRY live names
    ``style:<s>_q<1-5>``  a quintile of one standardized style exposure at the
                          window end (the panel's own column, so the styles are
                          already orthogonal to the sectors and to each other)
    ``cell:<sector>|v<1-3>``  a sector crossed with a tercile of the volatility
                          style, >= MIN_CELL names
    ``corner(resid-var q1)``  the lowest quintile of *in-window residual
                          variance* -- not a characteristic at all but the pool
                          ``residual_selection.py``'s null (c) drew from, and
                          the one basket whose ratio (~1.12) is already known
    """
    idx = np.flatnonzero(present)
    names = pd.Index(tickers)[idx]
    styles = STYLES if styles is None else styles
    style_columns = {s: win.X_T[idx, 1 + len(ch.SECTOR_COLUMNS) + j]
                     for j, s in enumerate(styles)}
    baskets = {}

    industry = industries.reindex(names).fillna("Unknown").to_numpy()
    for label, count in Counter(industry).items():
        if count >= MIN_INDUSTRY:
            baskets[f"industry:{label}"] = idx[industry == label]

    for style, column in style_columns.items():
        bucket = quantile_bucket(column, 5)
        for q in range(5):
            baskets[f"style:{style}_q{q + 1}"] = idx[bucket == q]

    sector = sectors.reindex(names).fillna("Unknown").to_numpy()
    vol_tercile = quantile_bucket(style_columns["volatility"], 3)
    for label in np.unique(sector):
        for t in range(3):
            cell = idx[(sector == label) & (vol_tercile == t)]
            if len(cell) >= MIN_CELL:
                baskets[f"cell:{label}|v{t + 1}"] = cell

    var_i = win.e[:, idx].var(axis=0, ddof=1)
    baskets[CORNER] = idx[quantile_bucket(var_i, 5) == 0]
    return baskets


def scan_baskets(win, baskets: dict, null: NullCache) -> list:
    """One row per basket: its ratio, its null's mean and 95th percentile."""
    var_i = win.e.var(axis=0, ddof=1)
    rows = []
    for label, idx in baskets.items():
        ratios = null(len(idx))
        rows.append({
            "basket": label, "n": len(idx),
            "ratio": basket_ratio(win.e, var_i, idx),
            "null_mean": float(np.nanmean(ratios)),
            "null_p95": float(np.nanpercentile(ratios, 95)),
        })
    return rows


# ---------------------------------------------------------------------------
# Stage 1: the Barra route -- within-sub-industry pairwise correlation
# ---------------------------------------------------------------------------

def industry_correlations(corr: np.ndarray, industry: np.ndarray,
                          sector: np.ndarray, T: int) -> list:
    """Mean pairwise residual correlation inside each sub-industry, three ways.

    For a sub-industry with n names and ``n_pairs = n(n-1)/2`` pairs:

        within       the mean correlation of its own pairs
        same_sector  the mean over pairs with one leg in the sub-industry and
                     the other elsewhere in the same GICS sector -- the right
                     baseline, because the sector factor is already a column
                     and its removal pushes every within-sector pair to about
                     -1/n_s whether or not an industry effect exists
        across       the mean over pairs whose other leg is in another sector

    ``z = (within - same_sector) / se`` with ``se = (1/sqrt(T-1))/sqrt(n_pairs)``,
    the standard error of a mean of ``n_pairs`` independent sample correlations.
    The pairs inside a group are *not* independent (they share names), so a real
    industry factor inflates z faster than the formula allows: read it as a
    ranking, and as an upper bound on significance.
    """
    rows = []
    for label in np.unique(industry):
        in_group = industry == label
        n = int(in_group.sum())
        if n < MIN_INDUSTRY:
            continue
        block = corr[np.ix_(in_group, in_group)]
        n_pairs = n * (n - 1) // 2
        within = float(block[np.triu_indices(n, k=1)].mean())

        group_sector = sector[in_group][0]
        same = (sector == group_sector) & ~in_group
        other = (sector != group_sector)
        cross = corr[np.ix_(in_group, ~in_group)]
        same_sector = float(cross[:, same[~in_group]].mean()) if same.any() else np.nan
        across = float(cross[:, other[~in_group]].mean()) if other.any() else np.nan

        se = (1.0 / np.sqrt(T - 1)) / np.sqrt(n_pairs)
        rows.append({"industry": label, "n": n, "within": within,
                     "same_sector": same_sector, "across": across,
                     "z": (within - same_sector) / se})
    return rows


# ---------------------------------------------------------------------------
# Stage 2: the leading eigenvector of a basket's residual sub-panel
# ---------------------------------------------------------------------------

def subpanel_pc1(panel: np.ndarray, idx: np.ndarray) -> dict:
    """PC1 of the standardized residual sub-panel of one basket.

    The sub-panel is (T, n); each column is demeaned and divided by its own
    window standard deviation, so the correlation matrix has trace n and an
    eigenvalue divided by n reads as a share of the basket's residual variance.
    With T = 104 against n of order tens, the sub-panel's own Marchenko-Pastur
    edge ``(1 + sqrt(n/T))^2`` is much *lower* relative to n than the whole
    universe's -- a 40-name basket has an edge at 0.05 n where the 440-name
    universe's sits at 0.021 n -- so "PC1 clears the edge" is a real statement
    about the basket and not a restatement of the universe's spectrum.

    The eigenvector is returned in the basket's own name order; its sign is
    arbitrary and is fixed by the caller.
    """
    T = panel.shape[0]
    n = len(idx)
    Z = panel[:, idx]
    Z = Z - Z.mean(axis=0)
    Z = Z / Z.std(axis=0)
    # T x T Gram: same nonzero spectrum as the n x n correlation matrix, and
    # the right-singular vectors are the eigenvectors in name space.
    U, singular, Vt = np.linalg.svd(Z / np.sqrt(T), full_matrices=False)
    eigenvalues = singular ** 2
    edge = (1.0 + np.sqrt(n / T)) ** 2
    return {
        "n": n,
        "eig1_frac": float(eigenvalues[0] / n),
        "edge_frac": float(edge / n),
        "clears_edge": float(eigenvalues[0] > edge),
        "pc1_return": Z @ Vt[0],                # (T,) the basket's own factor return
        "pc1_loading": Vt[0],                   # (n,) in the basket's name order
    }


def align_sign(loading: np.ndarray, names: pd.Index,
               previous: pd.Series | None) -> tuple:
    """Flip PC1 so it points the same way as the previous window's.

    An eigenvector's sign is arbitrary, so the per-window correlations of PC1
    with a macro series would be a coin flip and would average to nothing. The
    fix is to align each window to the one before it on the names they share;
    the baskets' membership changes slowly, so the overlap is nearly complete.
    With no previous window (the first, or a basket that has just appeared) the
    sign is fixed by making the loading sum positive, which is the natural
    convention for a co-movement factor: PC1 of a positively correlated block
    has same-signed loadings.

    Returns ``(flip, signed)`` -- the +/-1 the caller must apply to the *factor
    return* as well as to the loadings, and the signed loadings as a Series for
    the next window to align against.
    """
    series = pd.Series(loading, index=names)
    if previous is None:
        flip = float(np.sign(series.sum())) or 1.0
    else:
        shared = series.index.intersection(previous.index)
        overlap = float((series[shared] * previous[shared]).sum()) if len(shared) else 0.0
        flip = -1.0 if overlap < 0 else 1.0
    return flip, series * flip


def macro_changes(macro: pd.DataFrame, benchmark: pd.DataFrame,
                  weekly_index: pd.Index) -> pd.DataFrame:
    """Weekly changes of the macro series, on the weekly return calendar.

    ``macro`` is daily and ragged (a series is published at its own frequency
    and FRED leaves holes), so it is forward-filled onto the weekly dates before
    differencing: the value carried to a Friday is the last one published on or
    before it, which is what a weekly change of a quoted level means. Yields and
    spreads are quoted in percentage points and are differenced; VIX and the
    dollar index are levels and are log-differenced. SPY's weekly return is
    appended as ``spy`` -- the market as an observable, against the model's own
    market factor return, which is a regression coefficient and not the same
    thing.
    """
    aligned = macro.reindex(macro.index.union(weekly_index)).ffill().reindex(weekly_index)
    out = {}
    for column, how in MACRO_SERIES:
        if column not in aligned:
            continue
        series = aligned[column]
        out[column] = (series.diff() if how == "diff"
                       else np.log(series.where(series > 0)).diff())
    frame = pd.DataFrame(out, index=weekly_index)
    frame["spy"] = benchmark["SPY"].reindex(weekly_index)
    return frame


def correlate_pc1(pc1: np.ndarray, dates: pd.Index, macro: pd.DataFrame,
                  market_factor: np.ndarray) -> dict:
    """PC1's correlation with each macro change, and the joint R^2.

    Every correlation is measured *inside the window* -- the 104 weeks the
    eigenvector was estimated on -- so it is one number per window per series,
    and the report takes the median across windows. That is deliberate: a
    stitched-together series of overlapping windows would double-count weeks and
    could not be tested anyway. The joint R^2 is from an OLS of PC1 on all the
    series at once with an intercept, and is sign-invariant, so it is the one
    number in this block that does not depend on the alignment above.
    """
    block = macro.reindex(dates)
    block["market_factor"] = market_factor
    ok = block.notna().all(axis=1).to_numpy()
    y = pc1[ok]
    row = {}
    for column in block.columns:
        x = block[column].to_numpy()[ok]
        row[f"corr_{column}"] = (float(np.corrcoef(y, x)[0, 1])
                                 if x.std() > 0 else np.nan)
    X = np.column_stack([np.ones(ok.sum()), block.to_numpy()[ok]])
    row["R2_all"] = ols_r2(y, X)
    row["n_weeks"] = int(ok.sum())
    return row


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    """R^2 of a least-squares fit of ``y`` on ``X`` (intercept included in X)."""
    if len(y) <= X.shape[1] or y.std() == 0:
        return np.nan
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    return float(1.0 - residual.var() / y.var())


def explain_loadings(loading: np.ndarray, win, idx: np.ndarray,
                     sectors: np.ndarray, styles: list = None) -> dict:
    """Regress a basket's PC1 loadings on candidate exposures across its names.

    The question stage 2(b) asks is which *observable* number orders the names
    inside the basket the way PC1 does. Each candidate is regressed on its own
    (with an intercept) to give ``R2_<candidate>``, and all of them together to
    give ``R2_full``; the sector dummies are a block and are only meaningful
    jointly. Squares of the standardized styles are included because a linear
    style column is already in the model -- if the loadings line up with
    ``vol`` itself then the volatility style is simply mis-scaled, whereas
    lining up with ``vol^2`` is a curvature the model structurally cannot hold.

    All of this is measured at the window end, on the panel's own standardized
    exposures, so "vol" here is the orthogonalized volatility style and not a
    raw standard deviation.
    """
    offset = 1 + len(ch.SECTOR_COLUMNS)
    styles = STYLES if styles is None else styles
    style = {s: win.X_T[idx, offset + j] for j, s in enumerate(styles)}
    candidates = {
        "vol": style["volatility"], "vol2": style["volatility"] ** 2,
        "beta": style["beta"], "beta2": style["beta"] ** 2,
        "momentum": style["momentum"], "reversal": style["reversal"],
    }
    row = {}
    for name, x in candidates.items():
        row[f"R2_{name}"] = ols_r2(loading, np.column_stack([np.ones(len(x)), x]))

    labels = pd.Categorical(sectors[idx])
    dummies = np.zeros((len(idx), len(labels.categories)))
    dummies[np.arange(len(idx)), labels.codes] = 1.0
    row["R2_sector"] = ols_r2(loading, dummies)
    row["R2_full"] = ols_r2(loading, np.column_stack(
        [np.ones(len(idx))] + list(candidates.values()) + [dummies[:, 1:]]))
    return row


# ---------------------------------------------------------------------------
# Stage 3: candidate characteristic columns
# ---------------------------------------------------------------------------

def rolling_macro_beta(weekly: pd.DataFrame, driver: pd.Series,
                       window: int = ch.BETA_WEEKS) -> pd.DataFrame:
    """(dates, tickers) trailing ``window``-week regression slope on ``driver``.

    The same moment-difference construction ``characteristics.raw_styles`` uses
    for the market beta, on a different right-hand side: for each stock and each
    date, ``cov(r_i, driver) / var(driver)`` over the trailing window. Returns
    are NaN-filled with 0 for the rolling arithmetic and a value is kept only
    where the stock actually traded all ``window`` weeks, exactly as the style
    does -- a stock short of the history gets NaN and the cross-sectional
    standardization later turns that into 0, the mean.
    """
    r = weekly.fillna(0.0)
    d = driver.reindex(weekly.index).fillna(0.0)
    observed = weekly.notna().rolling(window, min_periods=1).sum() >= window

    mean_r = r.rolling(window).mean()
    mean_d = d.rolling(window).mean()
    mean_rd = r.mul(d, axis=0).rolling(window).mean()
    mean_dd = (d * d).rolling(window).mean()
    var_d = mean_dd - mean_d ** 2
    cov = mean_rd.sub(mean_r.mul(mean_d, axis=0))
    return cov.div(var_d.where(var_d > 0), axis=0).where(observed)


def candidate_raw_panels(ctx: dict, macro: pd.DataFrame,
                         flagged_industries: list) -> dict:
    """Everything stage 3 needs to build a candidate column at any date.

    Three of the candidates are whole (date, ticker) panels computed once here
    -- the two macro betas are 52-week rolling regressions and the sub-industry
    block is a constant map -- and two (``vol2``, ``lowvol``) are functions of
    the date's own standardized volatility style, which lives in the cached
    panel and is read there rather than rebuilt.
    """
    weekly_raw = ctx["weekly_raw"]
    return {
        "rate_beta": rolling_macro_beta(weekly_raw, macro["treasury_10y"]),
        "vix_beta": rolling_macro_beta(weekly_raw, macro["vix"]),
        "subind": flagged_industries,
        "industry_map": ctx["industry_map"],
    }


def candidate_columns(name: str, panel, raw: dict) -> np.ndarray:
    """The raw (pre-standardization) candidate column(s) at one date -> (N_t, m).

    Raw means "in its own units, NaN where the name has no value": the
    winsorizing, standardizing, orthogonalizing and rescaling that follow are
    ``characteristics.process_styles``, the pipeline's own, so a candidate
    enters X on exactly the terms a style does.

    ``vol2`` and ``lowvol`` are built from the date's *standardized* volatility
    style, which is already orthogonal to the sectors and to beta and momentum
    and reversal. Squaring it (or cutting it at its bottom quintile) breaks that
    orthogonality, which is the point -- the column that follows re-orthogonalizes
    the square against the linear term, so what enters X is the part of the
    curvature the existing styles cannot express.
    """
    tickers = panel.tickers
    if name in ("vol2", "lowvol"):
        vol = panel.X["volatility"].to_numpy(dtype=float)
        if name == "vol2":
            return vol[:, None] ** 2
        return (quantile_bucket(vol, 5) == 0).astype(float)[:, None]
    if name in ("rate_beta", "vix_beta"):
        return raw[name].loc[panel.date].reindex(tickers).to_numpy(dtype=float)[:, None]
    if name == "subind":
        industry = raw["industry_map"].reindex(tickers).fillna("Unknown").to_numpy()
        return np.column_stack([(industry == label).astype(float)
                                for label in raw["subind"]]) \
            if raw["subind"] else np.zeros((len(tickers), 0))
    raise KeyError(name)


def process_candidates(raw: np.ndarray, against: np.ndarray) -> np.ndarray:
    """``characteristics.process_styles`` with a wider block to orthogonalize against.

    Step for step the pipeline's own treatment of a style column -- winsorize
    the cross-section at +/- 3 sd and standardize it (which also sends a name
    with no value to 0, the mean), orthogonalize, rescale to unit spread -- with
    one difference: ``process_styles`` orthogonalizes a style against the sector
    dummies and the styles *before it in the list*, and a candidate column has
    to be orthogonalized against the sector dummies and all four existing
    styles, so ``against`` is the whole of X bar the market column (which the
    sector dummies sum to, so orthogonality to them implies orthogonality to
    it). Candidates in a block are orthogonalized against each other in order,
    exactly as the styles are.
    """
    N, m = raw.shape
    out = np.zeros((N, m))
    for j in range(m):
        x = ch.winsorize_and_standardize(raw[:, j])
        x = ch.orthogonalize(x, np.hstack([against, out[:, :j]]))
        spread = x.std()
        out[:, j] = x / spread if spread > 0 else x
    return out


def augmented_residual(panel, extra_raw: np.ndarray) -> tuple:
    """Re-run one date's constrained WLS with extra columns -> ``(e, f_extra)``.

    Every piece is the pipeline's own: ``process_candidates`` above is
    ``characteristics.process_styles``, and the solver and the sector
    restriction are ``characteristic_panel._date_solver``. A column left with no
    spread after the orthogonalization (a sub-industry dummy that happens to be
    an entire sector at this date, say) would make X singular and is dropped for
    this date only.

    ``_date_solver`` then rebuilds the sector restriction and the WLS solver on
    the widened X. It derives its style columns as "everything after the sector
    block", so appended columns are picked up with no change to it, and the
    restriction ``sum_s n_s f_s = 0`` is unchanged: the candidates are not
    sector dummies and do not enter it.

    Returns the residual as a Series on the date's tickers and the candidate
    block's own fitted factor returns.
    """
    X = panel.X.to_numpy(dtype=float)
    S = len(ch.SECTOR_COLUMNS)
    sector_block = X[:, 1:1 + S]

    processed = process_candidates(extra_raw, X[:, 1:])
    live = processed.std(axis=0) > DEAD_COLUMN
    X_aug = np.hstack([X, processed[:, live]])

    weights = panel.weights.to_numpy(dtype=float)
    solver, kept = cp._date_solver(X_aug, weights, sector_block.sum(axis=0))
    y = panel_returns(panel)
    f = np.zeros(X_aug.shape[1])
    f[kept] = solver @ y
    e = y - X_aug @ f
    f_extra = np.zeros(extra_raw.shape[1])
    f_extra[np.flatnonzero(live)] = f[X.shape[1]:]
    return pd.Series(e, index=panel.tickers), f_extra


def panel_returns(panel) -> np.ndarray:
    """The week's clipped returns the panel's own regression was run on.

    ``DatePanel`` stores ``X``, ``f`` and ``e`` but not ``y``; since ``e`` is
    exactly ``y - X f`` and both are stored, the response is recovered rather
    than re-read from the return panel. That keeps this function's regression
    on *identically* the same left-hand side as the model's own, including the
    clip and the cross-section, with no chance of the two drifting apart.
    """
    return (panel.e.to_numpy(dtype=float)
            + panel.X.to_numpy(dtype=float) @ panel.f.to_numpy(dtype=float))


class AugmentedPanels:
    """Per-date augmented residuals for one candidate, memoised across windows.

    Stage 1's residual is window-independent by construction (that is the whole
    point of ``characteristic_panel``), and so is stage 3's: the augmented
    regression at a date depends on the date's cross-section and exposures and
    nothing else. Consecutive windows overlap by all but a couple of weeks, so
    without memoising, each date's regression would be re-run about fifty times.
    """

    def __init__(self, model, raw: dict):
        self.model, self.raw, self.cache = model, raw, {}

    def residual(self, name: str, date) -> tuple:
        key = (name, date)
        if key not in self.cache:
            panel = self.model._panel(date)
            extra = candidate_columns(name, panel, self.raw)
            self.cache[key] = augmented_residual(panel, extra)
        return self.cache[key]

    def window(self, name: str, dates, universe) -> tuple:
        """(T, N) augmented residual panel and (T, m) candidate factor returns.

        Stacked the way ``CharacteristicFactorModel.fit`` stacks the model's
        own: each date's residual reindexed onto the window's universe, with a
        name the date's cross-section did not contain filled with 0 -- its
        return in the window is a filled 0 for the same reason.
        """
        pieces = [self.residual(name, date) for date in dates]
        E = np.nan_to_num(np.array([e.reindex(universe).to_numpy() for e, _ in pieces]))
        f = np.array([f_extra for _, f_extra in pieces])
        return E, f


# ---------------------------------------------------------------------------
# Stage 4: varimax rotation of the above-edge eigenvectors
# ---------------------------------------------------------------------------

def above_edge_eigenvectors(panel: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(n, m) eigenvectors of the residual correlation above the MP edge.

    The same object block A of ``residual_structure.py`` counts -- there are
    about eleven of them, tracking N/40 -- but here the vectors are wanted, not
    just the eigenvalues, so the standardized panel is taken through an SVD
    whose right-singular vectors are the eigenvectors in name space.
    """
    T = panel.shape[0]
    Z = panel[:, idx]
    Z = Z - Z.mean(axis=0)
    Z = Z / Z.std(axis=0)
    _, singular, Vt = np.linalg.svd(Z / np.sqrt(T), full_matrices=False)
    edge = (1.0 + np.sqrt(len(idx) / T)) ** 2
    return Vt[singular ** 2 > edge].T


def varimax(L: np.ndarray, max_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Varimax-rotate (n, m) loadings to maximise the variance of squared loadings.

    An eigenbasis of a correlation matrix is only defined up to rotation within
    the retained subspace, and the eigenvectors themselves are the wrong basis
    to read names off: PC1 is whatever direction has the most variance, so every
    later vector is forced orthogonal to it and ends up mixing groups. Varimax
    rotates inside the same subspace toward loadings that are large on a few
    names and near zero on the rest, which is the basis a *group* would show up
    in. It explains exactly the same total variance either way -- the rotation
    is orthogonal -- so nothing is added; it is only made legible.
    """
    n, m = L.shape
    if m < 2:
        return L
    rotation, previous = np.eye(m), 0.0
    for _ in range(max_iter):
        rotated = L @ rotation
        gradient = L.T @ (rotated ** 3
                          - rotated @ np.diag(np.diag(rotated.T @ rotated)) / n)
        u, singular, vt = np.linalg.svd(gradient)
        rotation = u @ vt
        criterion = singular.sum()
        if criterion < previous * (1 + tol):
            break
        previous = criterion
    return L @ rotation


def describe_rotated(factor: np.ndarray, names: pd.Index, industry: np.ndarray,
                     styles: dict) -> dict:
    """One rotated factor's top names, their sub-industries and style profile.

    ``top3_share`` is the share of the top ``TOP_NAMES`` names that fall in the
    three commonest sub-industries among them, and ``style_share`` the largest
    share falling in any one quintile of any one style -- the two ways a
    rotated factor can be "a group" rather than a smear. Half is the threshold
    the report flags at.
    """
    top = np.argsort(-np.abs(factor))[:TOP_NAMES]
    counts = Counter(industry[top])
    common = counts.most_common(3)
    style_share, style_label = 0.0, ""
    for style, column in styles.items():
        bucket = quantile_bucket(column, 5)[top]
        label, count = Counter(bucket).most_common(1)[0]
        if count / len(top) > style_share:
            style_share, style_label = count / len(top), f"{style}_q{label + 1}"
    return {
        "top_names": list(names[top]),
        "top_industries": [industry[i] for i in top],
        "top3_share": sum(c for _, c in common) / len(top),
        "top3_industries": ", ".join(label for label, _ in common),
        "style_share": style_share, "style_label": style_label,
        "mean_styles": {s: float(column[top].mean()) for s, column in styles.items()},
    }


# ---------------------------------------------------------------------------
# Pass 1: the basket scan
# ---------------------------------------------------------------------------

def collect_stage1(ctx: dict, every: int, n_boot: int, log=print) -> tuple:
    """Walk the calendar once, scoring every basket and every sub-industry.

    Returns three long frames -- one row per (date, basket), one per
    (date, sub-industry) and one per (date, portfolio) -- because the basket
    dictionary changes from window to window (a sub-industry can fall below
    ``MIN_INDUSTRY``, a sector x tercile cell can empty out) and a wide frame
    would be mostly holes.

    The portfolio frame is the same ``ratio`` applied to the *saved* weights of
    the deployed books rather than to an equal-weight basket: it is what the
    baskets are a diagnosis of, and it is the number a model change has to move
    to matter. The weights are held fixed across configurations (they come from
    the champion comparison run), so a fall is the same names measured twice.
    """
    rebalances, sectors, industries = ctx["rebalances"], ctx["sector_map"], ctx["industry_map"]
    log(f"  stage 1: {len(rebalances)} rebalances, recording every {every}, "
        f"n_boot={n_boot}")
    rng = np.random.default_rng(RNG_SEED)
    basket_rows, industry_rows, portfolio_rows = [], [], []
    start, recorded = time.perf_counter(), 0

    for step, date in enumerate(rebalances):
        if step % every:
            continue
        window, win, present, weights = window_pieces(ctx, date)
        tickers = pd.Index(window.active_tickers)
        idx = np.flatnonzero(present)
        var_i = win.e.var(axis=0, ddof=1)
        null = NullCache(win.e, var_i, idx, n_boot, rng)

        for row in scan_baskets(win, basket_dictionary(win, present, tickers,
                                                       sectors, industries,
                                                       ctx["styles"]), null):
            basket_rows.append({"date": date, **row})

        names = tickers[idx]
        corr = np.corrcoef(win.e[:, idx], rowvar=False)
        for row in industry_correlations(
                corr, industries.reindex(names).fillna("Unknown").to_numpy(),
                sectors.reindex(names).fillna("Unknown").to_numpy(), win.shape[0]):
            industry_rows.append({"date": date, **row})

        portfolio_rows.append({
            "date": date,
            **{label: weight_ratio(win.e, var_i, np.where(present, w, 0.0))
               for label, w in weights.items()},
        })

        recorded += 1
        if recorded % 25 == 0:
            log(f"    {recorded} windows ({date.date()}), "
                f"{time.perf_counter() - start:.0f}s")

    log(f"  stage 1: {recorded} windows in {time.perf_counter() - start:.0f}s")
    return (pd.DataFrame(basket_rows), pd.DataFrame(industry_rows),
            pd.DataFrame(portfolio_rows), recorded)


def summarize_baskets(rows: pd.DataFrame, n_windows: int) -> pd.DataFrame:
    """Per basket, summarised over the windows it exists in.

    ``excess`` is ``ratio - null_mean`` window by window and then medianed, not
    the difference of the two medians -- the null's mean moves with the basket's
    size, which moves with the window. ``flagged`` is the brief's rule: an
    excess over ``EXCESS_FLAG`` in more than ``FLAG_FRACTION`` of the windows the
    basket appears in, provided it appears in at least ``MIN_PRESENCE`` of them.
    """
    rows = rows.assign(excess=rows["ratio"] - rows["null_mean"],
                       above_p95=(rows["ratio"] > rows["null_p95"]).astype(float))
    grouped = rows.groupby("basket")
    table = pd.DataFrame({
        "windows": grouped.size(),
        "n_med": grouped["n"].median(),
        "ratio": grouped["ratio"].median(),
        "null_mean": grouped["null_mean"].median(),
        "excess": grouped["excess"].median(),
        "frac>p95": grouped["above_p95"].mean(),
        "frac_excess": grouped["excess"].apply(lambda s: float((s > EXCESS_FLAG).mean())),
    })
    table["present"] = table["windows"] / n_windows
    table["flagged"] = ((table["frac_excess"] > FLAG_FRACTION)
                        & (table["present"] >= MIN_PRESENCE))
    return table.sort_values("excess", ascending=False)


def summarize_industries(rows: pd.DataFrame) -> pd.DataFrame:
    grouped = rows.groupby("industry")
    return pd.DataFrame({
        "windows": grouped.size(),
        "n_med": grouped["n"].median(),
        "within": grouped["within"].median(),
        "same_sector": grouped["same_sector"].median(),
        "across": grouped["across"].median(),
        "z": grouped["z"].median(),
        "frac_z>2": grouped["z"].apply(lambda s: float((s > 2).mean())),
    }).sort_values("z", ascending=False)


# ---------------------------------------------------------------------------
# Pass 2: discovery, confirmation and the unsupervised check
# ---------------------------------------------------------------------------

def collect_stages_234(ctx: dict, every: int, n_boot: int, discovery: list,
                       holdout: list, flagged_industries: list, log=print) -> tuple:
    """Walk the calendar a second time, now that stage 1 has named the baskets.

    A second pass rather than one long one because stage 1's flags are a
    *summary over windows* -- which baskets to look at is not known until the
    whole calendar has been scanned -- and because the per-window fit is cheap
    (the factor model reads cached per-date panels; no GARCH is fitted here),
    so the second walk costs seconds.
    """
    rebalances, sectors, industries = ctx["rebalances"], ctx["sector_map"], ctx["industry_map"]
    macro = macro_changes(ctx["data"]["macro"], ctx["data"]["benchmark_weekly_ret"],
                          ctx["dates"])
    augmented = AugmentedPanels(
        ctx["model"], candidate_raw_panels(ctx, macro, flagged_industries))

    log(f"  stages 2-4: {len(discovery)} baskets, {len(CANDIDATES)} candidates, "
        f"{len(flagged_industries)} sub-industry dummies")
    rng = np.random.default_rng(RNG_SEED + 1)
    previous_pc1 = {}
    stage2_rows, stage3_rows, stage4_rows = [], [], []
    last_window_factors = None
    start, recorded = time.perf_counter(), 0

    for step, date in enumerate(rebalances):
        if step % every:
            continue
        window, win, present, weights = window_pieces(ctx, date)
        tickers = pd.Index(window.active_tickers)
        idx_all = np.flatnonzero(present)
        industry = industries.reindex(tickers).fillna("Unknown").to_numpy()
        sector = sectors.reindex(tickers).fillna("Unknown").to_numpy()
        baskets = basket_dictionary(win, present, tickers, sectors, industries,
                                    ctx["styles"])

        # -- stage 2: name each discovery basket's leading eigenvector -------
        for label in discovery:
            idx = baskets.get(label)
            if idx is None or len(idx) < MIN_INDUSTRY:
                continue
            block = subpanel_pc1(win.e, idx)
            flip, signed = align_sign(block.pop("pc1_loading"), tickers[idx],
                                      previous_pc1.get(label))
            previous_pc1[label] = signed
            loading, pc1 = signed.to_numpy(), block.pop("pc1_return") * flip
            row = {"date": date, "basket": label, **block}
            row.update(correlate_pc1(pc1, window.train_weekly.index, macro,
                                     win.f[:, 0]))
            row.update(explain_loadings(loading, win, idx, sector, ctx["styles"]))
            stage2_rows.append(row)

        # -- stage 3: re-fit with each candidate column ---------------------
        targets = {label: baskets[label] for label in discovery + holdout
                   if label in baskets}
        stage3_rows.append({"date": date, **stage3_row(
            "base", win.e, win.f[:, 0], np.zeros((win.shape[0], 0)),
            targets, weights, idx_all, n_boot, rng)})
        for name in CANDIDATES:
            E, f_extra = augmented.window(name, window.train_weekly.index, tickers)
            stage3_rows[-1].update(stage3_row(name, E, win.f[:, 0], f_extra,
                                              targets, weights, idx_all, n_boot, rng))

        # -- stage 4: varimax on the whole-universe residual -----------------
        rotated = varimax(above_edge_eigenvectors(win.e, idx_all))
        offset = 1 + len(ch.SECTOR_COLUMNS)
        styles = {s: win.X_T[idx_all, offset + j]
                  for j, s in enumerate(ctx["styles"])}
        described = [describe_rotated(rotated[:, j], tickers[idx_all],
                                      industry[idx_all], styles)
                     for j in range(rotated.shape[1])]
        for factor in described:
            stage4_rows.append({"date": date, **{k: v for k, v in factor.items()
                                                 if k not in ("top_names", "top_industries",
                                                              "mean_styles")},
                                **{f"mean_{s}": v for s, v in factor["mean_styles"].items()}})
        last_window_factors = (date, described)

        recorded += 1
        if recorded % 25 == 0:
            log(f"    {recorded} windows ({date.date()}), "
                f"{time.perf_counter() - start:.0f}s")

    log(f"  stages 2-4: {recorded} windows in {time.perf_counter() - start:.0f}s")
    return (pd.DataFrame(stage2_rows), pd.DataFrame(stage3_rows).set_index("date"),
            pd.DataFrame(stage4_rows), last_window_factors)


def stage3_row(level: str, E: np.ndarray, market_factor: np.ndarray,
               f_extra: np.ndarray, targets: dict, weights: dict,
               pool: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    """Every stage-1 ratio, recomputed on one residual panel -> ``{level.item: value}``.

    ``level`` is ``"base"`` for the model's own residual ``e`` and the
    candidate's name for ``e'``. The *basket memberships are not redefined* --
    they are the ones stage 1 built from ``e`` -- so the comparison is the same
    names measured twice, which is what makes the fall in a ratio attributable
    to the new column rather than to the corner having moved.

    Two nulls are reported, both the baseline the ratios are supposed to fall
    *toward* and both numbers that must not move if a candidate is doing
    anything but rescaling the residual: ``random(basket sizes)`` averaged over
    the target baskets' own sizes -- mostly sub-industries of five to ten names,
    which span many sectors and so sit near 0.96 -- and ``random(corner size)``
    at the corner's ~88 names, which is the ~0.88 the brief quotes. The
    baseline is a function of basket size, because the weekly sector-mean
    removal only pushes a basket negative to the extent its names share sectors.
    ``top5_share`` is the share of the residual's total variance in its five
    leading covariance eigenvalues -- what the model's k = 5 residual PCA block
    would be fitting -- and ``resid_vol%`` its annualised average level, so a
    candidate that lowers every ratio by shrinking the residual is visible.
    """
    var_i = E.var(axis=0, ddof=1)
    null = NullCache(E, var_i, pool, n_boot, rng)
    row = {f"{level}.{label}": basket_ratio(E, var_i, idx)
           for label, idx in targets.items()}
    row.update({f"{level}.{label}": weight_ratio(E, var_i, w)
                for label, w in weights.items()})
    row[f"{level}.random(basket sizes)"] = float(np.mean(
        [np.nanmean(null(len(idx))) for idx in targets.values()])) if targets else np.nan
    if CORNER in targets:
        row[f"{level}.random(corner size)"] = float(np.nanmean(null(len(targets[CORNER]))))

    eigenvalues = np.linalg.eigvalsh(np.cov(E, rowvar=False))[::-1]
    row[f"{level}.top5_share"] = float(eigenvalues[:5].sum() / eigenvalues.sum())
    row[f"{level}.resid_vol%"] = float(np.sqrt(var_i.mean())) * ANNUALISE

    if f_extra.shape[1]:
        live = f_extra.std(axis=0, ddof=1) > 0
        correlations = [np.corrcoef(column, market_factor)[0, 1]
                        for column in f_extra[:, live].T]
        # A block candidate has one factor return per column; its volatility is
        # averaged over them and its market correlation taken at the worst
        # (largest absolute) column, which is the one that would matter.
        row[f"{level}.factor_vol%"] = float(f_extra[:, live].std(axis=0, ddof=1).mean()
                                            ) * ANNUALISE if live.any() else np.nan
        row[f"{level}.corr_market"] = (float(max(correlations, key=abs))
                                       if correlations else np.nan)
        row[f"{level}.n_columns"] = float(live.sum())
    return row


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def summarize_stage2(rows: pd.DataFrame, columns) -> pd.DataFrame:
    """Median over windows of the named columns, one row per discovery basket."""
    present = [c for c in columns if c in rows]
    return rows.groupby("basket")[present].median()


def stage3_table(records: pd.DataFrame, items: list) -> pd.DataFrame:
    """Median ratio per (item, level): rows are baskets, columns are candidates."""
    levels = ["base"] + CANDIDATES
    data = {}
    for level in levels:
        data[level] = pd.Series(
            {item: records[f"{level}.{item}"].median()
             for item in items if f"{level}.{item}" in records})
    return pd.DataFrame(data)


def summarize_stage4(rows: pd.DataFrame) -> pd.DataFrame:
    """How often a rotated factor concentrates, and in what."""
    concentrated = rows[rows["top3_share"] >= 0.5]
    industry_counts = Counter()
    for triple in concentrated["top3_industries"]:
        industry_counts[triple] += 1
    table = pd.DataFrame(industry_counts.most_common(10),
                         columns=["top-3 sub-industries", "factor-windows"])
    table["share of concentrated"] = table["factor-windows"] / max(len(concentrated), 1)
    return table


def report_stage1(stage1: pd.DataFrame, industries: pd.DataFrame,
                  portfolios: pd.DataFrame, discovery: list,
                  flagged_industries: list, every: int, n_boot: int,
                  n_windows: int, ctx: dict, out) -> None:
    """The header and stage 1's two tables — the scan and the Barra route.

    Split out of ``report`` so that ``--stage1-only`` prints exactly the same
    tables it always did. Stage 1 is the *score*: it says which groups co-move
    inside the residual and by how much, which is the number to compare across
    model configurations. Stages 2-4 are discovery — what the group is, what it
    correlates with, whether a candidate column removes it — and they are the
    expensive ones.
    """
    out.rule("CO-MOVING GROUPS IN THE CHARACTERISTIC MODEL'S RESIDUAL")
    out(f"Model:    {rs.describe_model(ctx['cov_spec'])}, K_char = {ctx['K_char']}")
    out.rule("CO-MOVING GROUPS IN THE CHARACTERISTIC MODEL'S RESIDUAL")
    out(f"Windows:  {n_windows} rebalance dates (every {every}th of the champion "
        f"calendar), n_boot={n_boot} random baskets per basket per window")
    out("Panel:    e, the stage-1 characteristic residual, before the k = 5 residual PCA.")
    out("Ratio:    equal-weight w over a basket, w' Cov(e) w / w' diag(Cov(e)) w.")
    out("Baseline: a random basket sits BELOW 1.0, not at it -- the weekly sector-mean")
    out("          removal makes the average within-sector pair slightly negative -- and")
    out("          how far below depends on the basket's size, because a small basket")
    out("          spans many sectors and shares few of them. Every basket here is")
    out("          therefore scored against random baskets of its OWN size: ~0.97 at")
    out("          five to ten names, ~0.81 at the corner's ~88. (residual_selection.py")
    out("          quotes 0.88 for minvar's own concentrated weights over ~64 names.)")
    out("IN-SAMPLE BY CONSTRUCTION: every window is measured on the 104 weeks the")
    out("model was fitted on. The question is structural, not predictive.")

    out.rule("1. BASKET SCAN -- top 25 by median excess over the random null")
    out("excess      = median over windows of (ratio - null_mean), window by window")
    out("frac>p95    = share of windows where the basket beat its null's 95th pct")
    out("frac_excess = share of windows where the excess cleared "
        f"{EXCESS_FLAG}")
    out(f"flagged     = frac_excess > {FLAG_FRACTION} and the basket exists in at "
        f"least {MIN_PRESENCE:.0%} of windows")
    out("")
    out.table(stage1.head(25))
    out("")
    out(f"FLAGGED ({int(stage1['flagged'].sum())} of {len(stage1)} baskets):")
    flagged = stage1[stage1["flagged"]]
    out.table(flagged if len(flagged) else pd.DataFrame({"basket": []}))
    out("")
    out("For contrast, the five baskets with the smallest excess:")
    out.table(stage1.tail(5))
    out("")
    out("The corner, and the style quintiles, verbatim:")
    keep = [b for b in stage1.index if b == CORNER or b.startswith("style:")]
    out.table(stage1.loc[keep].sort_values("excess", ascending=False))

    out.rule("1b. WITHIN-SUB-INDUSTRY RESIDUAL CORRELATION (the Barra route) -- top 20 by z")
    out("within      mean pairwise residual correlation inside the sub-industry")
    out("same_sector mean over pairs with the other leg elsewhere in the same GICS sector")
    out("across      mean over pairs whose other leg is in a different sector")
    out("z           (within - same_sector) / se,  se = (1/sqrt(T-1)) / sqrt(n_pairs)")
    out("            -- pairs inside a group share names and are not independent, so")
    out("            this is a ranking and an upper bound on significance, not a test.")
    out("")
    out.table(industries.head(20), decimals=4)
    out("")
    out(f"sub-industries with median z > 2: "
        f"{int((industries['z'] > 2).sum())} of {len(industries)}; "
        f"with median z > 3: {int((industries['z'] > 3).sum())}")
    out("")
    out("1c. THE SAME RATIO ON THE DEPLOYED WEIGHTS (median / IQR over windows)")
    out("    w' Cov(e) w / w' diag(Cov(e)) w with the saved oos weights, not an")
    out("    equal-weight basket. The weights come from the champion comparison")
    out("    run and are the same in every configuration, so this is the same")
    out("    names measured twice. 1.0 is a diagonal residual for that book.")
    out("")
    out.table(portfolios.describe().T[["50%", "25%", "75%", "mean"]]
              .rename(columns={"50%": "median", "25%": "q25", "75%": "q75"}),
              decimals=4)



def report(stage1: pd.DataFrame, industries: pd.DataFrame, stage2: pd.DataFrame,
           stage3: pd.DataFrame, stage4: pd.DataFrame, last_factors,
           portfolios: pd.DataFrame, discovery: list, holdout: list,
           flagged_industries: list, every: int, n_boot: int, n_windows: int,
           ctx: dict, out) -> None:
    """Print every table, in the order the module docstring introduces them."""
    report_stage1(stage1, industries, portfolios, discovery, flagged_industries,
                  every, n_boot, n_windows, ctx, out)

    out.rule("2. DISCOVERY ON THE FLAGGED BASKETS (median over windows)")
    out(f"Baskets carried forward: the corner plus the {len(discovery) - 1} flagged "
        f"baskets with the largest excess.")
    out("")
    out("-- 2a. Is there a leading direction at all? PC1 of the basket's own")
    out("       standardized residual sub-panel, against that sub-panel's own MP edge.")
    out("")
    out.table(summarize_stage2(stage2, ["n", "eig1_frac", "edge_frac", "clears_edge"]),
              decimals=4)
    out("")
    out("-- 2b. What does PC1's weekly factor return correlate with?")
    out("       Weekly macro changes over the same 104 weeks; spy is SPY's weekly")
    out("       return and market_factor the model's own market regression coefficient.")
    out("       R2_all is a joint OLS on all of them (sign-invariant).")
    out("")
    macro_columns = ["corr_" + c for c, _ in MACRO_SERIES] + \
                    ["corr_spy", "corr_market_factor", "R2_all"]
    out.table(summarize_stage2(stage2, macro_columns), decimals=3)
    out("")
    out("-- 2c. What explains PC1's loadings across the basket's names?")
    out("       Each R2 is a univariate regression of the (sign-aligned) loadings on")
    out("       that exposure at the window end; R2_sector is the sector dummy block")
    out("       within the basket and R2_full everything at once. A sub-industry")
    out("       basket sits in ONE sector, so its R2_sector is 0 by construction, and")
    out("       its R2_full is NaN when the basket has fewer names than regressors --")
    out("       neither is a finding. The corner spans sectors and both are real there.")
    out("")
    out.table(summarize_stage2(stage2, ["R2_vol", "R2_vol2", "R2_beta", "R2_beta2",
                                        "R2_momentum", "R2_reversal", "R2_sector",
                                        "R2_full"]), decimals=3)

    out.rule("3. CONFIRMATION -- the same ratios after re-fitting with a candidate column")
    out("Each candidate is winsorized, standardized, orthogonalized against the sector")
    out("dummies and the four existing styles and rescaled -- characteristics.process_")
    out("styles, the pipeline's own -- appended to X, and the date's constrained")
    out("weighted cross-sectional regression re-run (characteristic_panel._date_solver).")
    out("Basket memberships are the ones stage 1 built on e, held fixed, so a fall is")
    out("the same names measured twice.")
    out("")
    out(f"subind adds up to {MAX_SUBIND_COLUMNS} sub-industry dummies -- the flagged")
    out("sub-industries with the largest excess, not all of them, so every number in")
    out("its column is a LOWER bound on what a full industry block would do:")
    out(f"  {', '.join(flagged_industries) if flagged_industries else '(none flagged)'}")
    out("")
    out("Median ratio over windows. The two `random` rows are the size-matched null")
    out("means -- the level a basket with no residual structure of its own sits at.")
    out("A candidate works if the baskets fall toward them and they do not move.")
    out("")
    out("An industry the `subind` block names collapses to ~0 BY CONSTRUCTION -- a")
    out("dummy removes that group's weekly mean, and an equal-weight basket of the")
    out("group is exactly the mean. Those rows are a check that the column was built,")
    out("not evidence. The evidence is the held-out rows (flagged industries the block")
    out("does NOT name), the corner, minvar and alpha.")
    out("")
    items = discovery + [f"{label}  [held out]" for label in holdout] \
        + list(rs.PORTFOLIOS) + ["random(basket sizes)", "random(corner size)"]
    table = stage3_table(stage3, discovery + holdout + list(rs.PORTFOLIOS)
                         + ["random(basket sizes)", "random(corner size)"])
    table.index = [f"{label}  [held out]" if label in holdout else label
                   for label in table.index]
    out.table(table.reindex(items).dropna(how="all"))
    out("")
    out("What each candidate did to the residual itself:")
    out("  top5_share   share of residual variance in the 5 leading covariance")
    out("               eigenvalues -- what the model's k = 5 block fits")
    out("  resid_vol%   annualised average residual volatility (the level)")
    out("  factor_vol%  the candidate column's own fitted factor return, annualised")
    out("  corr_market  its correlation with the model's market factor return -- a")
    out("               candidate that is the market again is not a new column")
    out("  n_columns    how many columns the candidate actually contributed")
    out("")
    out.table(stage3_table(stage3, ["top5_share", "resid_vol%", "factor_vol%",
                                    "corr_market", "n_columns"]))

    out.rule("4. UNSUPERVISED CHECK -- varimax on the above-edge eigenvectors")
    out("Rotated inside the retained subspace, so the variance explained is unchanged;")
    out("only the basis is made legible. top3_share is the share of a factor's top 15")
    out("names falling in its three commonest sub-industries, style_share the largest")
    out("share falling in one quintile of one style.")
    out("")
    out.table(pd.DataFrame({
        "factor-windows": [len(stage4)],
        "top3_share >= 0.5": [float((stage4["top3_share"] >= 0.5).mean())],
        "style_share >= 0.5": [float((stage4["style_share"] >= 0.5).mean())],
        "median top3_share": [stage4["top3_share"].median()],
        "median style_share": [stage4["style_share"].median()],
    }, index=["all rotated factors, all windows"]).T)
    out("")
    out("Commonest sub-industry triples among the concentrated factors:")
    out.table(summarize_stage4(stage4))
    out("")
    date, factors = last_factors
    out(f"The last window ({date.date()}) in full -- one line per rotated factor:")
    for j, factor in enumerate(factors):
        out(f"  RF{j + 1:02d}  top3={factor['top3_share']:.2f} "
            f"({factor['top3_industries']})  "
            f"style={factor['style_label']} {factor['style_share']:.2f}")
        out(f"        names: {' '.join(factor['top_names'])}")


class Report(rs.Report):
    """``residual_structure.Report`` -- collects the printed lines verbatim."""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=rs.DEFAULT_SPEC)
    parser.add_argument("--every", type=int, default=2,
                        help="record every Nth rebalance date (default: 2)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--output-dir", type=Path, default=rs.OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the printed report to this file")
    parser.add_argument("--save", type=Path, default=None,
                        help="write the per-window records to this directory")
    parser.add_argument("--stage1-only", action="store_true",
                        help="basket scan and within-sub-industry correlations only "
                             "(stages 2-4 are the expensive ones, and they are a "
                             "discovery step rather than a score)")
    rs.add_model_options(parser)
    args = parser.parse_args()

    pd.set_option("display.width", 220, "display.max_columns", 80)
    log = lambda text: print(text, file=sys.stderr, flush=True)      # noqa: E731
    every, n_boot = max(1, args.every), args.n_boot

    log("Loading data and preparing the characteristic factor model...")
    ctx = setup(args.spec, args.output_dir, options=args)

    basket_rows, industry_rows, portfolio_rows, n_windows = collect_stage1(
        ctx, every, n_boot, log=log)
    stage1 = summarize_baskets(basket_rows, n_windows)
    industries = summarize_industries(industry_rows)

    # The corner is always carried into stage 2, flagged or not: it is the
    # basket whose excess motivated the whole question.
    flagged = [b for b in stage1[stage1["flagged"]].index if b != CORNER]
    discovery = [CORNER] + flagged[:MAX_DISCOVERY]
    flagged_industries = [b.split(":", 1)[1] for b in flagged
                          if b.startswith("industry:")][:MAX_SUBIND_COLUMNS]
    if not flagged_industries:
        flagged_industries = [i for i in industries.index[:MAX_SUBIND_COLUMNS]
                              if industries.loc[i, "z"] > 2]
    # Flagged sub-industries the `subind` block does *not* name. A named one
    # collapses to ~0 by construction (a dummy removes its weekly mean, which
    # is what an equal-weight basket of it is), so the held-out ones are the
    # only industry rows in stage 3 that carry information.
    holdout = [b for b in flagged if b.startswith("industry:")
               and b.split(":", 1)[1] not in flagged_industries
               and b not in discovery][:3]

    if args.stage1_only:
        out = Report()
        report_stage1(stage1, industries, portfolio_rows.set_index("date"),
                      discovery, flagged_industries, every, n_boot, n_windows,
                      ctx, out)
        if args.out:
            out.write(Path(args.out))
            log(f"Wrote {args.out}")
        return 0

    stage2, stage3, stage4, last_factors = collect_stages_234(
        ctx, every, n_boot, discovery, holdout, flagged_industries, log=log)

    out = Report()
    report(stage1, industries, stage2, stage3, stage4, last_factors,
           portfolio_rows.set_index("date"), discovery, holdout,
           flagged_industries, every, n_boot, n_windows, ctx, out)
    if args.out:
        out.write(Path(args.out))
        log(f"Wrote {args.out}")
    if args.save:
        directory = Path(args.save)
        directory.mkdir(parents=True, exist_ok=True)
        for name, frame in [("baskets", basket_rows), ("industries", industry_rows),
                            ("portfolios", portfolio_rows),
                            ("stage2", stage2), ("stage3", stage3.reset_index()),
                            ("stage4", stage4)]:
            frame.to_parquet(directory / f"residual_clusters_{name}.parquet")
        log(f"Wrote per-window records to {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
