"""The macro columns the alpha estimators read by default.

Why this list is written out instead of derived from the frame
--------------------------------------------------------------
``macro_kalman`` (and the since-removed ``l1_adaptive``) used to default to "every column of
``macro.parquet`` except ``cpi``". That made the alpha model's input set a
side effect of ``DataConfig.fred_series``: adding a FRED series for the *risk*
side (per-factor VIX gammas, sector implied-vol regressors) silently widened
Phi, changed every mu, and moved the whole backtest — with nothing in the spec
or the diff to say so.

So the default is pinned here, in one place, and it is a *whitelist*: a column
present in the macro frame but absent from this list is ignored by default.
``macro_kalman`` still accepts an explicit ``macro_cols`` (several specs pin a
six-column subset for reproducibility), which overrides this entirely.

These are the 30 daily/weekly series of the 2026-09 macro panel — the 31 FRED
series that existed before the Cboe implied-vol block was added, minus ``cpi``
(monthly, and the only one the old default excluded). The order is the order
the columns are selected in, so it is kept as it was: it fixes the column order
of the Phi regression, and changing it would move the numbers.

Adding a column here is a deliberate alpha-model change: it moves every macro
strategy's results, so it belongs in a spec's ``macro_cols`` override first and
only becomes a default once a regression run says what it did.
"""

DEFAULT_MACRO_COLS = [
    # Rates
    "treasury_10y",
    "treasury_2y",
    "treasury_30y",
    "treasury_3m",
    "treasury_5y",
    "treasury_1y",
    "tips_10y",
    "tips_5y",
    "fed_funds",
    "inflation_breakeven",
    "fwd_inflation_5y5y",
    # Curve shape
    "term_spread_10y2y",
    "term_spread_10y3m",
    # Credit
    "hy_oas",
    "bbb_spread",
    "ig_oas",
    "bb_oas",
    "ccc_oas",
    # Equity vol
    "vix",
    # Commodities
    "wti_oil",
    "ovx",
    "natgas",
    # FX
    "usd_index",
    "jpyusd",
    "usdeur",
    # Funding / liquidity
    "sofr",
    "reverse_repo",
    "fed_balance_sheet",
    # Activity
    "jobless_claims",
    "continued_claims",
]

__all__ = ["DEFAULT_MACRO_COLS"]
