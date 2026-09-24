"""
Characteristic ("small Barra") factor exposures X_t for one training window.

The exposure matrix at a weekly date t is (N, K_char), one row per stock in the
window's universe, with the columns in this fixed order:

    market          1 for every stock
    sector dummies  twelve columns, always: the eleven GICS sectors and
                    "Unknown", which takes any stock whose sector is missing
                    from ``data["constituents"]`` (a historical index member
                    that is no longer listed there). The column set is *fixed*
                    rather than "the sectors present", so K_char is the same
                    number at every date and a factor return means the same
                    thing across dates; a sector with nobody in it on some date
                    simply has an all-zero column, and the regression that
                    estimates the factor returns drops it for that date only
                    (see ``characteristic_panel.py``).
    styles          beta, momentum, reversal, volatility, rate_beta -- in that
                    order, all five by default since 2026-09-19, and a spec may
                    drop any of them (``factor_model.styles``). ``size`` and
                    ``value`` and six annual fundamental styles exist too and are
                    **off** by default; they come after the five and are
                    described below.
    industries      GICS sub-industry dummies, **on by default** since
                    2026-09-19 (``factor_model.industries``): one column per
                    sub-industry, nested inside the sectors. See
                    "Sub-industries" below.

The styles, all measured on the *full* weekly return history available up to t
(so the first week of a window still has two years of history behind it):

    beta        slope of the stock's weekly return on SPY
                (``data["benchmark_weekly_ret"]["SPY"]``) over the trailing 52
                weeks, shrunk toward 1:
                    beta = (1 - beta_shrink) * b_hat + beta_shrink * 1
                ``beta_shrink = 0.5`` is halfway.
    momentum    cumulative return over weeks t-52 .. t-5 -- twelve months
                skipping the most recent month, the standard momentum
                definition: prod(1 + r) - 1 over those 48 weeks.
    reversal    cumulative return over the last 4 weeks, prod(1 + r) - 1.
    volatility  sample standard deviation of the last 26 weekly returns.
    rate_beta   slope of the stock's weekly return on the weekly *change* in
                the 10-year Treasury yield over the trailing 52 weeks -- the
                same moment-difference regression as ``beta``, on a different
                right-hand side. A default since 2026-09-19; it is the one
                style that needs the macro panel, so a run without one has to
                name the other four (``styles: [beta, momentum, reversal,
                volatility]``). What it is for: the residual diagnostics
                (``scripts/residual_clusters.py``) found a rate-sensitive
                direction in the characteristic residual that no existing
                column spans -- it is uncorrelated with the market factor
                (0.04) and removing it lowers the residual co-movement of the
                rate-sensitive sub-industries (Regional Banks 3.57 -> 3.19,
                Payments 2.57 -> 2.05) and of the deployed books.

And the two optional ones, both from the SEC EDGAR fundamentals slice
(``data["fundamentals"]``, ``pipeline/data/fundamentals.py``) joined to the
weekly date by *filing* date -- the latest filing on or before t, never the
period it covers:

    size        log market capitalisation, ``log(price_t * shares)``, with
                ``shares`` the cover-page count from that filing and ``price_t``
                the last daily close on or before t.
    value       book-to-market, ``book equity / (price_t * shares)``, with book
                equity from the same filing.

And six more, added 2026-09-24 for Stage C (``ANNUAL_STYLES``), each from the
latest *10-K* on or before t (the annual report only -- see
``pipeline.data.fundamentals.extract_annual_fundamentals`` for the tags):

    profitability   operating income / book equity (Novy-Marx 2013, FF 2015)
    investment      log asset growth over the fiscal year (HXZ 2015, FF 2015);
                    the premium is on *low* investment
    accruals        (net income - operating cash flow) / assets (Sloan 1996)
    earnings_yield  net income / (price_t * shares)
    payout          (common dividends + buybacks) / (price_t * shares)
                    (Boudoukh, Michaely, Richardson & Roberts 2007)
    leverage        long-term debt / assets

The two yields share ``size``'s market capitalisation; the other four are ratios
of one filing's own numbers and do not move between 10-Ks.

All eight are ``OPTIONAL_STYLES`` and ``FUNDAMENTAL_STYLES``: a spec that wants them
names them (``styles: [beta, momentum, reversal, volatility, rate_beta, size,
value]``), and ``CharacteristicFactorModel.prepare`` then demands the
fundamentals panel and raises a sentence about the spec if it has never been
pulled. A name with no filing on or before t -- or none inside
``MAX_FILING_AGE_DAYS`` -- has no value for them and so takes the
cross-sectional median exposure, which after standardization is exactly 0; see
``weekly_fundamental_values`` for why that is the right default and what the
price panel's dividend adjustment costs.

**History requirements.** At each t a stock needs at least 26 of the last 26
weekly returns for ``reversal`` and ``volatility``, and at least 52 of the last
52 for ``beta``, ``momentum`` and ``rate_beta``. A stock short of 26 gets 0 --
the cross-sectional mean -- for *every* style; one with 26 but not 52 gets 0
for the 52-week styles and real values for reversal and volatility.

**Cross-sectional processing**, applied independently at each t and to each
style column:

1. *Winsorize* at +/- 3 standard deviations: the column is clipped to
   ``mean +/- 3 * std``, both measured over the stocks that have a value.
2. *Standardize*: subtract the winsorized mean, divide by the winsorized
   standard deviation, so the valid stocks have mean 0 and standard deviation 1.
   Stocks without a value are then set to 0, which is that mean.
3. *Orthogonalize* against the sector dummies -- regress the column on the
   sector dummy block (plain OLS across stocks, no weights) and keep the
   residual -- and then against the styles already processed, in the order
   listed above (Gram-Schmidt). Because the sector dummies sum to the market
   column, the residual is orthogonal to the constant too, so a style is
   orthogonal to the market column as well and its cross-sectional mean is
   exactly 0. The *sub-industry* dummies are deliberately not part of this
   step, so that a style column is the same number whether the industry block
   is on or off and the option changes only what it adds.
4. *Rescale* to unit standard deviation. A pure rescale cannot disturb the
   orthogonality established in step 3, and it restores the "mean 0, standard
   deviation 1" reading that makes a factor return a per-unit-of-exposure
   number.

So a style column ends up with mean 0, standard deviation 1, and exactly zero
inner product with every sector dummy and with every preceding style. The
market, sector and industry columns are left as raw 0/1 indicators.

**Sub-industries** (``factor_model.industries``, on by default since
2026-09-19). One 0/1 column per
GICS sub-industry, nested inside the sectors exactly as the sectors are nested
inside the market: the sector column stays the catch-all for its names, and a
sub-industry column is a deviation from its sector (the restriction that makes
that true is ``characteristic_panel.restriction_matrix``). Two thresholds, both
``industry_min_members``:

* which sub-industries get a column at all is decided once, on the *whole*
  ``constituents`` table -- a sub-industry needs that many tickers in it. The
  column set is therefore fixed, like the sector column set, so K_char does not
  depend on the date;
* whether a column is *live at a date* is decided on that date's cross-section:
  a sub-industry with fewer than ``industry_min_members`` members there has an
  all-zero column and its names are pooled into their sector, which is the same
  treatment an empty sector column gets.

A stock whose sector is ``Unknown`` never gets an industry dummy: the Unknown
bucket is "not in today's ``constituents``", and a name that is not there has
no sub-industry either.

**The Unknown bucket, and the SIC fallback** (``factor_model.sector_fallback``,
``"none"`` by default). About 150 names of the historical superset are in the
``Unknown`` sector dummy, which pools unrelated businesses whose only shared
feature is having left the index. ``sector_fallback: "sic"`` gives each of them
the sector its SEC filer SIC code maps to (``apply_sector_fallback``), leaving
it without a sub-industry. It is a partial answer to the point-in-time
classification problem below -- partial because SIC is coarse and is about the
*filer*, not about GICS revenue lines.

**Survivorship caveat, the same one the sectors carry.** ``constituents`` is
*today's* index membership and *today's* classification: a name that has left
the index is filed under ``Unknown`` and gets no sub-industry, and a name that
has been reclassified is filed under its current sub-industry for the whole
history. The industry block therefore sees the past through the present's
taxonomy. It is the same trade the sector block already makes -- the
point-in-time membership table decides *who is in the cross-section*, and only
the classification is current -- but it is sharper here, because there are 38
sub-industry columns against 12 sector ones and a sub-industry is a smaller,
more reclassifiable box.

Two notes on what these functions deliberately do *not* do:

* The weekly history is ``data["weekly_ret"]`` as loaded, not the clipped,
  NaN-filled frame the backtest builds for its windows. Winsorizing the
  cross-section at +/- 3 standard deviations is what protects the styles from a
  bad price print.
* The whole module is plain numpy/pandas functions taking data and dates. The
  factor model in ``factor_models.py`` owns the regression; this file owns the
  exposures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# The style factors a spec gets when it names none, in the column order they
# are built and orthogonalized in. ``rate_beta`` joined them on 2026-09-19:
# it is orthogonal to the market column (correlation 0.04), it lowers the
# residual co-movement of the held-out rate-sensitive baskets, and it costs one
# column -- see ``resolve_styles`` and the README's characteristic section.
DEFAULT_STYLES = ["beta", "momentum", "reversal", "volatility", "rate_beta"]

# Styles that exist but are *not* in the default set. ``size`` and ``value``
# joined on 2026-09-20 with the EDGAR fundamentals slice; they are off by
# default until the comparison in ``specs/fundamentals_compare.yaml`` says
# otherwise. This is also where a future style lands while it is being priced,
# and ``STYLE_ORDER`` below is built out of the two halves.
OPTIONAL_STYLES = ["size", "value", "profitability", "investment", "accruals",
                   "earnings_yield", "payout", "leverage"]

# Styles that need something other than the weekly return panel and SPY.
# ``rate_beta`` needs the 10-year yield out of the macro panel, which is why
# ``CharacteristicFactorModel.prepare`` resolves it once, up front, and fails
# with a sentence about the spec rather than mid-walk-forward.
MACRO_STYLES = ["rate_beta"]

# ...and the ones that need the SEC EDGAR fundamentals slice
# (``data['fundamentals']``, written by ``pipeline/data/fundamentals.py``) and
# the daily price panel. Same treatment as ``MACRO_STYLES``: ``prepare``
# resolves them once and raises a sentence about the spec if the parquet has
# never been pulled.
FUNDAMENTAL_STYLES = ["size", "value", "profitability", "investment", "accruals",
                      "earnings_yield", "payout", "leverage"]

# The six Stage C styles (2026-09-24), each an annual 10-K number. Split out
# because they read the annual columns of the EDGAR frame, which a parquet
# written before that date does not have -- ``weekly_fundamental_values`` builds
# only the fundamental styles a spec asks for, so an old parquet still serves
# ``size`` and ``value`` and fails with a sentence only if one of these is named.
# Order is the pre-registration's (specs/alpha_fundamentals.yaml), and it is the
# Gram-Schmidt order: each is orthogonalized against the ones before it.
ANNUAL_STYLES = ["profitability", "investment", "accruals", "earnings_yield",
                 "payout", "leverage"]

# Which EDGAR column each annual style reads, and whether that column is a
# dollar amount that the market capitalisation at the weekly date divides.
# The four ratios are finished in ``pipeline.data.fundamentals``; the two
# yields are not, because their denominator is a price that moves every week.
ANNUAL_STYLE_COLUMNS = {
    "profitability": ("profitability", False),
    "investment": ("investment", False),
    "accruals": ("accruals", False),
    "earnings_yield": ("net_income", True),
    "payout": ("payout_amount", True),
    "leverage": ("leverage", False),
}

# Every style, in the fixed order they are orthogonalized in. A spec's
# ``styles`` list is filtered and reordered to this (``resolve_styles``), since
# each column is orthogonalized against its predecessors and the order is
# therefore part of what a style *means*.
STYLE_ORDER = DEFAULT_STYLES + OPTIONAL_STYLES

# The macro column ``rate_beta`` regresses on -- the 10-year Treasury yield, as
# ``DataConfig.fred_series`` names it (FRED DGS10).
RATE_COLUMN = "treasury_10y"

# How old the newest filing behind a stock's fundamentals may be before the
# value is treated as missing. A company that has not filed in more than a year
# has either gone private, been acquired or stopped reporting, and carrying its
# last balance sheet forward for ever would put a stale size and a stale
# book-to-market into every later cross-section. 400 days rather than 365
# because a late 10-K is normal and a missed quarter is not a delisting.
MAX_FILING_AGE_DAYS = 400

# Lookbacks, in weeks.
BETA_WEEKS = 52
VOL_WEEKS = 26
REVERSAL_WEEKS = 4
MOMENTUM_SKIP_WEEKS = 5        # the last month, skipped
MOMENTUM_WEEKS = BETA_WEEKS - MOMENTUM_SKIP_WEEKS + 1   # 48 weeks, t-52 .. t-5

# The label a stock with no sector in ``constituents`` is filed under.
UNKNOWN_SECTOR = "Unknown"

# The sector dummy columns, always all of them and always in this order, so
# K_char does not depend on which names happen to be in the cross-section. The
# eleven GICS sectors as ``constituents`` spells them, plus the Unknown bucket.
GICS_SECTORS = [
    "Communication Services", "Consumer Discretionary", "Consumer Staples",
    "Energy", "Financials", "Health Care", "Industrials",
    "Information Technology", "Materials", "Real Estate", "Utilities",
]
SECTOR_COLUMNS = GICS_SECTORS + [UNKNOWN_SECTOR]

# Sub-industry dummy columns are named ``ind_<sub-industry>`` with the spaces
# and punctuation replaced, so a factor name is a legal identifier and reads
# unambiguously next to ``sector_Financials``.
INDUSTRY_PREFIX = "ind_"

# How many members a sub-industry needs -- in ``constituents`` to get a column
# at all, and in a date's cross-section for that column to be live there. Below
# it, the names are pooled into their sector. Five is where the residual
# diagnostics drew the line (``scripts/residual_clusters.py``, MIN_INDUSTRY):
# a pairwise within-group correlation measured on four names is mostly noise.
DEFAULT_INDUSTRY_MIN_MEMBERS = 5

# Floor on the trailing 26-week volatility used for the regression weights
# 1/sigma_i. 0.1% weekly volatility is two orders of magnitude below a normal
# stock's week, so it only ever catches a degenerate series (a name whose
# returns are mostly filled-in zeros) that would otherwise get an enormous
# weight in the cross-sectional regression.
VOL_FLOOR = 1e-3


# ---------------------------------------------------------------------------
# Which styles, and the inputs they need
# ---------------------------------------------------------------------------

def resolve_styles(styles=None) -> list:
    """A spec's ``styles`` setting -> the style columns to build, in order.

    ``None`` is the default set (``DEFAULT_STYLES``, all five since
    2026-09-19). A list is *filtered and reordered* to ``STYLE_ORDER``, because
    each style is orthogonalized against the ones before it: the order is part
    of what a column means, so it is the module's to fix rather than the spec's
    to choose.

    To run the four that need nothing but returns and SPY -- the default set
    before 2026-09-19, and the only set that runs without a macro panel -- name
    them: ``styles: [beta, momentum, reversal, volatility]``.

    An unrecognised name raises rather than being quietly dropped -- a typo in
    a spec would otherwise silently cost a factor.
    """
    if styles is None:
        return list(DEFAULT_STYLES)
    unknown = [s for s in styles if s not in STYLE_ORDER]
    if unknown:
        raise ValueError(
            f"Unknown style(s) {unknown}. Available: {STYLE_ORDER} "
            f"(the default set is {DEFAULT_STYLES})."
        )
    return [s for s in STYLE_ORDER if s in styles]


def weekly_rate_changes(macro: pd.DataFrame, weekly_index: pd.DatetimeIndex,
                        column: str = RATE_COLUMN) -> pd.Series:
    """Weekly change in a macro level, on the weekly return index.

    ``macro`` is the daily FRED panel. The level is taken as of each weekly
    date -- the last quote on or before it, so a series that does not print
    every day (or prints late) carries forward rather than dropping a week --
    and then differenced. For the 10-year yield the result is in percentage
    points per week, which is the unit ``rate_beta``'s slope is per.

    The first week has no previous level and comes back NaN, which the rolling
    regression behind ``rate_beta`` treats as it treats any missing week.
    """
    if macro is None or column not in getattr(macro, "columns", []):
        raise ValueError(
            f"The '{column}' macro column is required for the 'rate_beta' "
            f"style, which is on by default. Run collect_data(), or turn it "
            f"off with covariance.factor_model.styles: "
            f"[beta, momentum, reversal, volatility]."
        )
    level = pd.to_numeric(macro[column], errors="coerce").dropna()
    if level.empty:
        raise ValueError(f"The '{column}' macro column holds no observations.")
    return level.reindex(level.index.union(weekly_index)).ffill() \
                .reindex(weekly_index).diff()


def _asof_panel(fundamentals: pd.DataFrame, column: str,
                weekly_index: pd.DatetimeIndex) -> pd.DataFrame:
    """(T, N) panel of the latest filed ``column`` at each weekly date.

    The long EDGAR frame is pivoted to ``filed x ticker`` and carried forward
    onto the weekly index, which is exactly "the most recent filing on or before
    this Friday" -- the point-in-time join the whole slice exists for. A ticker's
    entries before its first filing stay NaN.

    A filing that reported one fact and not the other leaves a hole that the
    forward fill closes with the previous filing's value, which is right: the
    last *reported* book equity is what was known. What the fill must not do is
    run for ever, so a second forward fill of the filing dates themselves gives
    each cell the age of the filing behind it and anything older than
    ``MAX_FILING_AGE_DAYS`` is dropped.

    **The join is on (ticker, date), not on ticker.** A recycled symbol belongs
    to one company inside its index-membership window and to an unrelated one
    outside it, so the EDGAR frame carries a ``valid_from``/``valid_to`` pair per
    row (see ``pipeline.data.fundamentals``, "Point-in-time identity"). Cells
    outside that pair are blanked *after* the forward fill rather than before
    it, because the fill is what would otherwise carry SunTrust's 2019 balance
    sheet into Solidion's 2022 column.
    """
    wide = fundamentals.pivot_table(index="filed", columns="ticker",
                                    values=column, aggfunc="last")
    if wide.empty:
        return pd.DataFrame(index=weekly_index, dtype=float)

    # *When* each cell was reported, carried forward beside the value itself, so
    # that the fill can be aged. Both sides are pinned to nanosecond datetimes
    # rather than to whatever resolution pandas inferred for the index, because
    # the subtraction below is in real days and an inferred microsecond index
    # would make it come out a thousand times too small.
    reported = wide.index.to_numpy(dtype="datetime64[ns]")[:, None]
    stamp = pd.DataFrame(np.where(wide.notna(), reported, np.datetime64("NaT", "ns")),
                         index=wide.index, columns=wide.columns)

    union = wide.index.union(weekly_index)
    values = wide.reindex(union).ffill().reindex(weekly_index)
    filed = stamp.reindex(union).ffill().reindex(weekly_index)

    asked = weekly_index.to_numpy(dtype="datetime64[ns]")[:, None]
    age_days = (asked - filed.to_numpy()) / np.timedelta64(1, "D")
    return _mask_to_validity(values.where(age_days <= MAX_FILING_AGE_DAYS),
                             fundamentals)


def _mask_to_validity(panel: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Blank the cells of ``panel`` outside each ticker's identity window.

    Only tickers with a ``valid_from`` or a ``valid_to`` are touched -- that is
    the handful of recycled symbols an override resolved to their former holder.
    Everything else has ``NaT`` at both ends, meaning "this identity owns the
    symbol for the whole sample", and is left exactly as it was. A frame written
    before the identity columns existed has neither and is also left alone, so
    an old ``fundamentals.parquet`` still reads.
    """
    if "valid_from" not in fundamentals.columns or panel.empty:
        return panel
    bounds = (fundamentals.dropna(subset=["valid_from", "valid_to"], how="all")
                          .groupby("ticker")[["valid_from", "valid_to"]].first())
    dates = panel.index.to_numpy(dtype="datetime64[ns]")
    for ticker, row in bounds.iterrows():
        if ticker not in panel.columns:
            continue
        inside = np.ones(len(panel), dtype=bool)
        if pd.notna(row["valid_from"]):
            inside &= dates >= np.datetime64(row["valid_from"], "ns")
        if pd.notna(row["valid_to"]):
            inside &= dates <= np.datetime64(row["valid_to"], "ns")
        panel.loc[~inside, ticker] = np.nan
    return panel


def weekly_fundamental_values(fundamentals: pd.DataFrame, prices: pd.DataFrame,
                              weekly_index: pd.DatetimeIndex,
                              styles=None) -> dict:
    """Raw fundamental styles over the weekly index -> ``{style: (T, N) frame}``.

    ``styles`` names which of ``FUNDAMENTAL_STYLES`` to build; ``None`` is
    ``size`` and ``value``, what this function returned before the annual styles
    existed. Only the named ones are built, so a ``fundamentals.parquet``
    written before 2026-09-24 (no annual columns) still serves ``size`` and
    ``value``, and naming an annual style against it raises a sentence saying
    to re-pull.

    Both are a market capitalisation away from the EDGAR frame:

        market cap  = price(t) * shares as of the latest filing on or before t
        size        = log(market cap)
        value       = book equity / market cap          (book-to-market)

    The six annual styles (``ANNUAL_STYLES``) are each the latest 10-K's
    number, carried forward from its filing date by the same point-in-time join
    and the same ``MAX_FILING_AGE_DAYS`` limit -- 400 days is also right for an
    annual number, because a 10-K is due about 365 days after the last and a
    company more than a month late on it has stopped being a normal filer.
    ``earnings_yield`` and ``payout`` divide the 10-K's dollar amount by the
    market capitalisation at the weekly date, so they move with the price every
    week while the other four move only when a new 10-K is filed.

    ``prices`` is the *daily* close panel; the price used at a weekly date is
    the last close on or before it, so a Friday that is a market holiday takes
    Thursday's rather than dropping the week. Only the strictly positive part is
    kept: a non-positive market cap has no logarithm, and a zero one would make
    ``value`` infinite. Negative *book* equity is kept as it is -- a share
    buyback programme can take a perfectly healthy company's book equity below
    zero, so a negative book-to-market is information rather than an error, and
    the cross-sectional winsorization is what keeps the tail in hand.

    Names with no filing yet (or none inside ``MAX_FILING_AGE_DAYS``) come back
    NaN, which ``winsorize_and_standardize`` turns into 0 -- the cross-sectional
    mean exposure. That is the documented treatment of a missing style value
    everywhere in this module, and it is the right one here: a name whose size
    is unknown is assumed average-sized rather than tiny.

    **The split caveat.** ``prices`` is split- and dividend-adjusted and the
    share counts are as filed, so the two are on different bases. The split half
    is corrected upstream (``pipeline.data.fundamentals.split_adjust_shares``
    puts the share counts on the latest filing's basis, which is the price
    panel's); the dividend half is not, so market caps before about 2020 are too
    small by each name's cumulative dividend factor. See that function.
    """
    if fundamentals is None or getattr(fundamentals, "empty", True):
        raise ValueError(
            "The fundamental styles (size, value, and the annual ones) need "
            "data['fundamentals'] (the SEC "
            "EDGAR slice, output/data/fundamentals.parquet). Run "
            "`python run_experiment.py <spec> --update-data` with SEC_USER_AGENT "
            "set, or drop them from covariance.factor_model.styles."
        )
    if prices is None or getattr(prices, "empty", True):
        raise ValueError(
            "The fundamental styles need data['prices'] (the daily close "
            "panel) to turn shares outstanding into a market capitalisation."
        )

    styles = ["size", "value"] if styles is None else list(styles)
    unknown = [s for s in styles if s not in FUNDAMENTAL_STYLES]
    if unknown:
        raise ValueError(f"{unknown} are not fundamental styles; "
                         f"those are {FUNDAMENTAL_STYLES}.")
    missing = sorted({ANNUAL_STYLE_COLUMNS[s][0] for s in styles
                      if s in ANNUAL_STYLE_COLUMNS}
                     - set(fundamentals.columns))
    if missing:
        raise ValueError(
            f"The annual fundamental style(s) {[s for s in styles if s in ANNUAL_STYLES]} "
            f"need the column(s) {missing} of fundamentals.parquet, which a file "
            f"written before 2026-09-24 does not have. Re-pull the EDGAR slice "
            f"(`python run_experiment.py <spec> --update-data`; the cached "
            f"company facts are enough, no network needed inside their age gate), "
            f"or drop them from covariance.factor_model.styles."
        )

    shares = _asof_panel(fundamentals, "shares", weekly_index)
    close = prices.reindex(prices.index.union(weekly_index)).ffill() \
                  .reindex(weekly_index)
    close = close.reindex(columns=shares.columns)
    market_cap = (close * shares).where(lambda x: x > 0)

    out = {}
    for style in styles:
        if style == "size":
            out[style] = np.log(market_cap)
        elif style == "value":
            equity = _asof_panel(fundamentals, "book_equity", weekly_index)
            out[style] = equity.reindex(columns=shares.columns) / market_cap
        else:
            column, per_market_cap = ANNUAL_STYLE_COLUMNS[style]
            annual = _asof_panel(fundamentals, column, weekly_index) \
                .reindex(columns=shares.columns)
            out[style] = annual / market_cap if per_market_cap else annual
    return out


# ---------------------------------------------------------------------------
# Sector dummies
# ---------------------------------------------------------------------------

SECTOR_FALLBACKS = ("none", "sic")


def apply_sector_fallback(constituents: pd.DataFrame, fundamentals: pd.DataFrame,
                          method: str = "none"):
    """``constituents`` with the ``Unknown`` bucket thinned out -> ``(frame, n)``.

    The ``Unknown`` sector dummy is "not in today's ``constituents``": a name
    that was in the index at some past date and has since been acquired,
    delisted or renamed. On the real universe that is about 150 names sharing
    one dummy, which is not a sector -- it is a box of unrelated businesses
    whose only common feature is having left.

    ``method="sic"`` gives each of them the sector its SEC filer classification
    maps to (``pipeline.data.fundamentals.sic_to_sector``). The SIC code is a
    property of the *filer*, is set once and essentially never revised, and is
    therefore point-in-time in the only sense that matters here: it does not
    encode anything that happened after the date it is used at. It is also
    coarse and sometimes plainly wrong about what a company does today -- the
    mapping's docstring says how coarse -- which is why it is a fallback for
    names that have no classification at all rather than a replacement for the
    GICS sectors of the names that do.

    Returns the new frame and how many names it resolved. A resolved name gets
    a sector and **no sub-industry**: SIC has nothing at GICS sub-industry
    granularity, and inventing one would put a delisted name into a live
    sub-industry factor. It therefore keeps the treatment the ``Unknown`` names
    already had from the industry block -- pooled into their sector -- while
    the sector it is pooled into stops being ``Unknown``.

    ``method="none"`` returns the frame unchanged and 0, so the caller can
    always call this and the default path is exactly what it was.
    """
    if method not in SECTOR_FALLBACKS:
        raise ValueError(f"factor_model.sector_fallback must be one of "
                         f"{list(SECTOR_FALLBACKS)}, got {method!r}.")
    if method == "none":
        return constituents, 0
    if fundamentals is None or getattr(fundamentals, "empty", True) \
            or "sic" not in fundamentals.columns:
        raise ValueError(
            "factor_model.sector_fallback: sic needs the 'sic' column of "
            "data['fundamentals'] (the SEC EDGAR slice, "
            "output/data/fundamentals.parquet). Run "
            "`python run_experiment.py <spec> --update-data` with SEC_USER_AGENT "
            "set, or leave sector_fallback at 'none'."
        )
    from ..data.fundamentals import sic_to_sector      # local: data layer, not estimation

    classified = set(constituents.loc[constituents["sector"].notna(), "ticker"])
    # Sorted by filing date and taking the *first*, so a ticker that carries two
    # identities gets the SIC of the one that held it earliest — which, for the
    # only names this function touches (those absent from today's constituents,
    # i.e. names that have left the index), is the identity that was the index
    # member. The recycled symbols that used to arrive here with a present-day
    # company's SIC no longer arrive at all: ``download_fundamentals`` leaves
    # them unresolved, so they have no row and keep the ``Unknown`` dummy.
    codes = (fundamentals.dropna(subset=["sic"])
                         .sort_values("filed")
                         .drop_duplicates("ticker")
                         .set_index("ticker")["sic"])

    rows = []
    for ticker, sic in codes.items():
        if ticker in classified:
            continue
        sector = sic_to_sector(sic)
        if sector is not None:
            rows.append({"ticker": ticker, "sector": sector})
    if not rows:
        return constituents, 0

    # Reindexed onto the table's own columns, so the resolved names arrive with
    # a ticker, a sector and nothing else -- ``name`` and ``industry`` are NaN,
    # which is what "a sector and no sub-industry" looks like downstream.
    added = pd.DataFrame(rows).reindex(columns=constituents.columns)
    out = pd.concat([constituents[~constituents["ticker"].isin(added["ticker"])],
                     added], ignore_index=True)
    return out, len(added)


def sector_dummies(constituents: pd.DataFrame, universe: list):
    """Sector dummy block for a universe -> ``(names, D)`` with D (N, 12) of 0/1.

    ``constituents`` is the ``ticker`` / ``sector`` frame from the data dict.
    The columns are always ``SECTOR_COLUMNS`` -- the eleven GICS sectors and
    ``Unknown`` -- whatever the universe holds, so the exposure matrix has the
    same width and the same meaning at every date. Stocks missing from
    ``constituents``, or with a null sector, land in ``Unknown``; a sector with
    nobody in this universe gets an all-zero column, which the caller drops
    from the regression for that date (an all-zero column would make X
    singular) but keeps in X.

    A sector name in ``constituents`` that is not one of the eleven is an error
    worth hearing about rather than silently bucketing, so it raises.
    """
    lookup = dict(zip(constituents["ticker"], constituents["sector"]))
    unknown_sectors = {s for s in lookup.values()
                       if not (s is None or pd.isna(s)) and s not in SECTOR_COLUMNS}
    if unknown_sectors:
        raise ValueError(
            f"constituents holds sector(s) {sorted(unknown_sectors)} that are not GICS "
            f"sectors. characteristics.GICS_SECTORS is the fixed column set: {GICS_SECTORS}"
        )

    index = {name: j for j, name in enumerate(SECTOR_COLUMNS)}
    D = np.zeros((len(universe), len(SECTOR_COLUMNS)))
    for i, ticker in enumerate(universe):
        sector = lookup.get(ticker)
        sector = UNKNOWN_SECTOR if sector is None or pd.isna(sector) else sector
        D[i, index[sector]] = 1.0
    return list(SECTOR_COLUMNS), D


# ---------------------------------------------------------------------------
# Sub-industry dummies
# ---------------------------------------------------------------------------

def industry_column_set(constituents: pd.DataFrame, min_members: int) -> tuple:
    """The fixed sub-industry column set -> ``(labels, sector_index)``.

    ``labels`` are the sub-industries of ``constituents`` with at least
    ``min_members`` tickers in it, sorted so the column order is deterministic;
    ``sector_index[j]`` is the position in ``SECTOR_COLUMNS`` of the sector
    sub-industry ``labels[j]`` belongs to.

    Deciding the column set on the whole table rather than on a date's
    cross-section is what keeps K_char the same at every date, exactly as the
    fixed ``SECTOR_COLUMNS`` does: a sub-industry that is short of members on
    some date gets an all-zero column there (``industry_dummies``), not a
    missing one.

    GICS nests sub-industries strictly inside sectors, so a sub-industry that
    ``constituents`` spreads over two sectors is a data error rather than
    something to average over, and it raises.
    """
    frame = constituents[["ticker", "sector", "industry"]].copy() \
        if "industry" in constituents else None
    if frame is None:
        raise ValueError(
            "The sub-industry block needs an 'industry' column in "
            "data['constituents']. Re-run collect_data(), or set "
            "factor_model.industries: false."
        )
    frame = frame[frame["industry"].notna() & frame["sector"].notna()]
    frame = frame[frame["sector"].isin(SECTOR_COLUMNS)]

    spread = frame.groupby("industry")["sector"].nunique()
    if (spread > 1).any():
        raise ValueError(
            f"constituents puts sub-industry(ies) {sorted(spread[spread > 1].index)} "
            f"in more than one GICS sector; a sub-industry nests inside exactly one."
        )

    counts = frame["industry"].value_counts()
    labels = sorted(counts[counts >= min_members].index)
    sector_of = frame.drop_duplicates("industry").set_index("industry")["sector"]
    sector_index = np.array([SECTOR_COLUMNS.index(sector_of[label]) for label in labels],
                            dtype=int)
    return labels, sector_index


def industry_column_names(constituents: pd.DataFrame,
                          min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS) -> list:
    """The sub-industry dummy column names, without building the dummies.

    ``industry_dummies`` returns the same list alongside the (N, n_ind) block;
    this is for callers that only need to know what the columns are *called* --
    the diagnostics under ``scripts/``, which label the factor columns of a
    finished run against a constituents table and have no universe to build
    dummies over.
    """
    labels, _ = industry_column_set(constituents, min_members)
    return [INDUSTRY_PREFIX + _industry_slug(label) for label in labels]


def industry_dummies(constituents: pd.DataFrame, universe: list, min_members: int):
    """Sub-industry dummy block for a universe -> ``(names, D, sector_index)``.

    ``D`` is (N, n_ind) of 0/1 over the fixed column set
    (``industry_column_set``), with one rule on top of "1 where the stock is in
    that sub-industry": a column with fewer than ``min_members`` members *in
    this universe* is zeroed. Those names keep their sector dummy and nothing
    else, which is what "pooled to their sector" means -- the estimate a
    five-name group cannot support is simply not attempted, and the caller
    drops the all-zero column from that date's regression (see
    ``characteristic_panel._date_solver``).

    A stock missing from ``constituents``, or with a null sector or industry,
    gets no dummy at all: it is in the ``Unknown`` sector bucket, which has no
    sub-industries under it.
    """
    labels, sector_index = industry_column_set(constituents, min_members)
    names = industry_column_names(constituents, min_members)
    D = np.zeros((len(universe), len(labels)))
    if not labels:
        return names, D, sector_index

    lookup = dict(zip(constituents["ticker"], constituents["industry"]))
    sectors = dict(zip(constituents["ticker"], constituents["sector"]))
    position = {label: j for j, label in enumerate(labels)}
    for i, ticker in enumerate(universe):
        sector = sectors.get(ticker)
        if sector is None or pd.isna(sector) or sector not in SECTOR_COLUMNS:
            continue                       # Unknown sector -> no sub-industry
        j = position.get(lookup.get(ticker))
        if j is not None:
            D[i, j] = 1.0

    D[:, D.sum(axis=0) < min_members] = 0.0
    return names, D, sector_index


def _industry_slug(label: str) -> str:
    """``"Regional Banks"`` -> ``"Regional_Banks"`` -- a legal identifier.

    Only the characters that would make a factor name awkward to type or to
    read in a column header are touched; the words themselves are left alone,
    so ``ind_Regional_Banks`` is still recognisably the GICS label.
    """
    out = []
    for char in label:
        out.append(char if char.isalnum() else "_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


# ---------------------------------------------------------------------------
# Which columns sit where
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ColumnLayout:
    """Where each kind of column sits in X, and which sector each industry is in.

    The regression in ``characteristic_panel.py`` needs three things from the
    exposure matrix that the numbers themselves do not say: which columns are
    the sector dummies (they carry the ``sum_s n_s f_s = 0`` restriction),
    which are the sub-industry dummies (they carry one such restriction per
    sector), and which sector each sub-industry belongs to. This carries them,
    so that the regression never has to guess from the column names.

    The column order is always ``[market | sectors | styles | industries]``.
    The industries come last, after the styles, so that the named part of the
    factor space -- market, sectors and styles, the columns that were there
    before the block existed -- stays a single contiguous slice and can be one
    block of F (see ``factor_models.CharacteristicFactorModel``).
    """
    names: tuple                 # the K_char column names, in order
    n_styles: int
    industry_sector: tuple       # (n_ind,) index into SECTOR_COLUMNS per column

    @property
    def K(self) -> int:
        return len(self.names)

    @property
    def n_industries(self) -> int:
        return len(self.industry_sector)

    @property
    def sectors(self) -> slice:
        return slice(1, 1 + len(SECTOR_COLUMNS))

    @property
    def styles(self) -> slice:
        start = 1 + len(SECTOR_COLUMNS)
        return slice(start, start + self.n_styles)

    @property
    def industries(self) -> slice:
        start = 1 + len(SECTOR_COLUMNS) + self.n_styles
        return slice(start, start + self.n_industries)

    @property
    def named(self) -> slice:
        """Market, sectors and styles: the block the industries were added to."""
        return slice(0, 1 + len(SECTOR_COLUMNS) + self.n_styles)


# ---------------------------------------------------------------------------
# Raw style values over a block of weekly dates
# ---------------------------------------------------------------------------

def rolling_slope(r: pd.DataFrame, driver: pd.Series, window: int) -> pd.DataFrame:
    """(T, N) trailing ``window``-week regression slope of each column on ``driver``.

    ``cov(r_i, d) / var(d)`` over the trailing window, written as differences
    of rolling means so that the whole panel is one vectorised pass. Weeks
    where the driver does not vary at all give NaN rather than a division by
    zero. Both ``beta`` (driver = SPY's return) and ``rate_beta`` (driver = the
    weekly change in the 10-year yield) are this function; the gating on how
    many weeks the stock actually traded is the caller's.
    """
    d = driver.reindex(r.index).fillna(0.0)
    mean_r = r.rolling(window).mean()
    mean_d = d.rolling(window).mean()
    mean_rd = r.mul(d, axis=0).rolling(window).mean()
    mean_dd = (d * d).rolling(window).mean()
    var_d = mean_dd - mean_d ** 2
    cov = mean_rd.sub(mean_r.mul(mean_d, axis=0))
    return cov.div(var_d.where(var_d > 0), axis=0)


def raw_styles(weekly_history: pd.DataFrame, benchmark_weekly: pd.Series,
               dates: pd.Index, styles: list, beta_shrink: float = 0.5,
               rate_changes: pd.Series = None,
               fundamental_values: dict = None):
    """Raw (pre-standardization) style values -> ``{style: (T, N) DataFrame}``.

    ``weekly_history`` is the full weekly return history for the window's
    universe, up to and including the last date in ``dates``; the extra history
    before ``dates[0]`` is the lookback the styles need. ``benchmark_weekly``
    is SPY's weekly return over the same index, and ``rate_changes`` the weekly
    change in the 10-year yield over it (``weekly_rate_changes``), required
    only when ``rate_beta`` is asked for. ``fundamental_values`` is
    ``weekly_fundamental_values``' ``{style: (T, N) frame}`` over the
    *whole* panel, required only when one of ``FUNDAMENTAL_STYLES`` is asked
    for; unlike every other style it is not computed from ``weekly_history``,
    so it arrives ready-made and is only sliced to this window's names and
    dates. Each returned frame is indexed by ``dates``; entries a stock does
    not have enough history for are NaN, and the caller turns them into the
    cross-sectional mean.

    The formulas are in the module docstring. Returns and the drivers are
    NaN-filled with 0 for the rolling arithmetic, and the *count* of genuinely
    observed weeks is what gates a value, so a filled zero never contributes to
    a value that is kept.
    """
    r = weekly_history.fillna(0.0)
    spy = benchmark_weekly.reindex(weekly_history.index).fillna(0.0)
    observed = weekly_history.notna()
    log_r = np.log1p(r.clip(lower=-0.99))

    # How many of the last 52 / 26 weeks the stock actually traded.
    n_52 = observed.rolling(BETA_WEEKS, min_periods=1).sum()
    n_26 = observed.rolling(VOL_WEEKS, min_periods=1).sum()
    has_52 = n_52 >= BETA_WEEKS
    has_26 = n_26 >= VOL_WEEKS

    out = {}
    if "beta" in styles:
        # b = cov_52(r_i, spy) / var_52(spy), both as moment differences.
        b_hat = rolling_slope(r, spy, BETA_WEEKS)
        out["beta"] = ((1.0 - beta_shrink) * b_hat + beta_shrink).where(has_52)

    if "rate_beta" in styles:
        if rate_changes is None:
            raise ValueError(
                "The 'rate_beta' style needs the weekly change in the 10-year "
                "yield; pass rate_changes=weekly_rate_changes(macro, index)."
            )
        # The same 52-week regression as beta, on d(10y yield) instead of SPY.
        # Not shrunk toward anything: unlike a market beta, whose population
        # mean is 1 by construction, a rate beta has no such anchor -- the
        # cross-sectional standardization below is what controls its spread.
        out["rate_beta"] = rolling_slope(r, rate_changes, BETA_WEEKS).where(has_52)

    if "momentum" in styles:
        # prod(1 + r) - 1 over weeks t-52 .. t-5: a 48-week rolling log sum,
        # shifted back by the 5 weeks that are skipped.
        cum = log_r.rolling(MOMENTUM_WEEKS).sum().shift(MOMENTUM_SKIP_WEEKS)
        out["momentum"] = np.expm1(cum).where(has_52)

    if "reversal" in styles:
        out["reversal"] = np.expm1(log_r.rolling(REVERSAL_WEEKS).sum()).where(has_26)

    if "volatility" in styles:
        out["volatility"] = r.rolling(VOL_WEEKS).std(ddof=1).where(has_26)

    # The fundamental styles carry no return-history requirement: a name has a
    # size as soon as it has filed, however few weeks it has traded. The gates
    # above are about estimating a moment from weekly returns, and these
    # estimate nothing -- they are a filed number, or one divided by a price.
    for name in FUNDAMENTAL_STYLES:
        if name not in styles:
            continue
        if not fundamental_values or name not in fundamental_values:
            raise ValueError(
                f"The {name!r} style needs the fundamentals panel; pass "
                f"fundamental_values=weekly_fundamental_values(fundamentals, "
                f"prices, index)."
            )
        out[name] = fundamental_values[name].reindex(
            index=weekly_history.index, columns=weekly_history.columns)

    return {name: frame.reindex(dates) for name, frame in out.items()}


def trailing_vol(weekly_history: pd.DataFrame, dates: pd.Index) -> np.ndarray:
    """(T, N) trailing 26-week return volatility, for the regression weights.

    Same quantity as the ``volatility`` style before any standardization. A
    stock without 26 observed weeks gets that date's cross-sectional median, and
    every value is floored at ``VOL_FLOOR``.
    """
    r = weekly_history.fillna(0.0)
    observed = weekly_history.notna()
    has_26 = observed.rolling(VOL_WEEKS, min_periods=1).sum() >= VOL_WEEKS
    vol = r.rolling(VOL_WEEKS).std(ddof=1).where(has_26).reindex(dates)
    vol = vol.T.fillna(vol.median(axis=1)).T          # fill a row with its own median
    return np.maximum(vol.fillna(VOL_FLOOR).values, VOL_FLOOR)


# ---------------------------------------------------------------------------
# Cross-sectional standardization and orthogonalization
# ---------------------------------------------------------------------------

def winsorize_and_standardize(x: np.ndarray, n_std: float = 3.0) -> np.ndarray:
    """Clip to ``mean +/- n_std * std``, then rescale to mean 0 / std 1.

    Moments are taken over the finite entries only; NaN entries come back as 0,
    which is the standardized cross-sectional mean. A column with no spread
    comes back all zeros.

    One pass, on the raw moments: a handful of moderate outliers are pulled
    well in, but a single enormous one inflates the standard deviation it is
    measured against and barely moves. That is the intended behaviour -- the
    styles are returns and volatilities, whose cross-section does not produce
    one value a hundred times the spread of the rest -- but it is why this is
    a guard rather than a robust estimator.
    """
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if not valid.any():
        return np.zeros_like(x)

    values = x[valid]
    lo, hi = values.mean() - n_std * values.std(), values.mean() + n_std * values.std()
    clipped = np.clip(values, lo, hi)

    spread = clipped.std()
    out = np.zeros_like(x)
    if spread > 0:
        out[valid] = (clipped - clipped.mean()) / spread
    return out


def orthogonalize(x: np.ndarray, against: np.ndarray) -> np.ndarray:
    """Residual of a plain cross-sectional OLS of ``x`` (N,) on ``against`` (N, m).

    ``against`` may be rank-deficient (the sector dummies plus earlier styles
    are not, but the least-squares solve does not care), so this uses
    ``np.linalg.lstsq``, whose minimum-norm solution gives the same residual
    either way. With no columns to regress on, ``x`` is returned unchanged.
    """
    if against.shape[1] == 0:
        return x
    coef, *_ = np.linalg.lstsq(against, x, rcond=None)
    return x - against @ coef


def process_styles(raw: np.ndarray, sector_block: np.ndarray) -> np.ndarray:
    """Standardize, orthogonalize and rescale one date's raw style block.

    ``raw`` is (N, n_styles) with NaN where a stock lacks the history, and
    ``sector_block`` the (N, S) sector dummies. Steps 1-4 of the module
    docstring, applied column by column in the given order; each column is
    orthogonalized against the sector dummies and against the columns already
    finished, then rescaled to unit standard deviation.
    """
    N, n_styles = raw.shape
    out = np.zeros((N, n_styles))
    for j in range(n_styles):
        x = winsorize_and_standardize(raw[:, j])
        x = orthogonalize(x, np.hstack([sector_block, out[:, :j]]))
        spread = x.std()
        out[:, j] = x / spread if spread > 0 else x
    return out


# ---------------------------------------------------------------------------
# The exposure panel for one window
# ---------------------------------------------------------------------------

def exposure_panel(weekly_history: pd.DataFrame, benchmark_weekly: pd.Series,
                   constituents: pd.DataFrame, universe: list, dates: pd.Index,
                   styles: list, beta_shrink: float = 0.5,
                   industries: bool = False,
                   industry_min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS,
                   rate_changes: pd.Series = None,
                   fundamental_values: dict = None):
    """Exposures for every weekly date in a window.

    Returns ``(X, layout, vol)``:

      X       (T, N, K_char) -- ``X[t]`` is the exposure matrix at ``dates[t]``,
              columns ``[market | sectors | styles | industries]``
      layout  the ``ColumnLayout``: the column names, how many of them are
              styles, and which sector each industry column belongs to. The
              per-date regression reads the sector and industry member counts
              off X itself, so the layout carries only what X cannot say.
      vol     (T, N) trailing 26-week volatility, for the 1/sigma regression
              weights

    ``industries=False`` leaves the industry slice empty, and then every column
    and every number here is what it was before the block existed. (The *risk
    model's* default is ``industries: true`` since 2026-09-19; this function
    takes whatever the caller asks for, and ``characteristic_panel`` passes the
    model's setting through.) ``weekly_history`` must cover ``dates`` plus at
    least 52 weeks before them.
    """
    sector_names, D = sector_dummies(constituents, universe)
    N, S = D.shape
    T = len(dates)

    if industries:
        industry_names, D_ind, industry_sector = industry_dummies(
            constituents, universe, industry_min_members)
    else:
        industry_names, D_ind = [], np.zeros((N, 0))
        industry_sector = np.zeros(0, dtype=int)

    raw = raw_styles(weekly_history, benchmark_weekly, dates, styles,
                     beta_shrink=beta_shrink, rate_changes=rate_changes,
                     fundamental_values=fundamental_values)
    # Keep the module's order, not the caller's and not the dict's.
    style_names = [s for s in STYLE_ORDER if s in raw]

    layout = ColumnLayout(
        names=tuple(["market"] + [f"sector_{s}" for s in sector_names]
                    + style_names + industry_names),
        n_styles=len(style_names),
        industry_sector=tuple(int(j) for j in industry_sector),
    )

    X = np.zeros((T, N, layout.K))
    X[:, :, 0] = 1.0                        # market
    X[:, :, layout.sectors] = D             # sectors, constant over the window
    X[:, :, layout.industries] = D_ind      # industries, likewise

    raw_block = np.stack([raw[s].values for s in style_names], axis=-1) \
        if style_names else np.zeros((T, N, 0))
    for t in range(T):
        X[t, :, layout.styles] = process_styles(raw_block[t], D)

    return X, layout, trailing_vol(weekly_history, dates)
