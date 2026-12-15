"""S&P 500 membership: current constituents (Wikipedia) and point-in-time history.

Historical snapshots come from two public GitHub mirrors — hanshof/sp500_constituents
(daily, 1996-present) and riazarbi/sp500-scraper (monthly iShares IVV holdings,
2006-present) — cached to ``sp500_historical_constituents.parquet``.
"""
import io
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm


def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers)
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    df = df[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]]
    df.columns = ["ticker", "name", "sector", "industry"]
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df


# ---------------------------------------------------------------------------
# Historical S&P 500 constituents (point-in-time membership)
# ---------------------------------------------------------------------------

def _normalize_ticker(t):
    """Normalize ticker symbols: BRK.B -> BRK-B (yfinance convention)."""
    return t.replace(".", "-").strip()


def _download_hanshof_constituents(verbose=True):
    """Download daily S&P 500 constituent snapshots from hanshof/sp500_constituents.

    Returns DataFrame [date, ticker] or None on failure.
    Daily snapshots from 1996-01-02 onward; kept as weekly (Fridays) to save memory.
    """
    url = ("https://raw.githubusercontent.com/hanshof/sp500_constituents/"
           "main/sp_500_historical_components.csv")
    if verbose:
        print("  Downloading historical S&P 500 constituents from hanshof/sp500_constituents...")
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
    except Exception as e:
        warnings.warn(f"Failed to download hanshof constituents ({e}).")
        return None

    raw = pd.read_csv(io.StringIO(resp.text))
    if "date" not in raw.columns or "tickers" not in raw.columns:
        warnings.warn("Unexpected columns in hanshof CSV. Expected 'date' and 'tickers'.")
        return None

    # Keep one snapshot per week (Friday) to match our rebalance schedule
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date").resample("W-FRI").last().dropna(subset=["tickers"]).reset_index()

    records = []
    for _, row in raw.iterrows():
        snap_date = row["date"]
        tickers_str = str(row["tickers"])
        for t in tickers_str.split(","):
            t = _normalize_ticker(t)
            if t and 1 <= len(t) <= 5 and t[0].isalpha():
                records.append({"date": snap_date, "ticker": t})

    if not records:
        warnings.warn("No constituent data parsed from hanshof.")
        return None

    hist_df = pd.DataFrame(records)
    hist_df = hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  hanshof: {len(hist_df)} records ({n_dates} weekly snapshots, "
              f"{n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


def _download_riazarbi_constituents(verbose=True):
    """Download monthly S&P 500 constituent snapshots from riazarbi/sp500-scraper.

    Uses iShares IVV holdings parquets (monthly snapshots from ~2006, daily from ~2022).
    Returns DataFrame [date, ticker] or None on failure.
    """
    if verbose:
        print("  Downloading historical S&P 500 constituents from riazarbi/sp500-scraper...")

    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github.v3+json"}

    try:
        resp = requests.get(
            "https://api.github.com/repos/riazarbi/sp500-scraper/git/trees/main",
            headers=headers, timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        ishares_sha = None
        for item in resp.json().get("tree", []):
            if item["path"] == "ishares":
                ishares_sha = item["sha"]
                break
        if ishares_sha is None:
            raise RuntimeError("ishares/ not found in repo tree")

        resp2 = requests.get(
            f"https://api.github.com/repos/riazarbi/sp500-scraper/git/trees/{ishares_sha}?recursive=1",
            headers=headers, timeout=15)
        if resp2.status_code != 200:
            raise RuntimeError(f"HTTP {resp2.status_code}")
        all_files = [t["path"].split("/")[-1] for t in resp2.json().get("tree", [])
                     if t["path"].startswith("sp500/parquet/") and t["path"].endswith(".parquet")]
    except Exception as e:
        warnings.warn(f"Failed to list iShares parquets ({e}).")
        return None

    if not all_files:
        warnings.warn("No parquet files found in riazarbi/sp500-scraper.")
        return None

    # Keep only one snapshot per month (last file of each month)
    monthly = {}
    for fname in sorted(all_files):
        ym = fname[:6]  # YYYYMM
        monthly[ym] = fname  # last file wins
    files = sorted(monthly.values())

    if verbose:
        print(f"  Found {len(all_files)} snapshots, using {len(files)} (monthly)")

    snapshots = {}
    base_url = "https://raw.githubusercontent.com/riazarbi/sp500-scraper/main/ishares/sp500/parquet"
    for fname in tqdm(files, desc="Fetching snapshots", disable=not verbose):
        date_str = fname.replace(".parquet", "")
        try:
            snap_date = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}")
        except Exception:
            continue

        url = f"{base_url}/{fname}"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.status_code != 200:
                continue
            snapshots[snap_date] = pd.read_parquet(io.BytesIO(resp.content))
        except Exception:
            continue
        time.sleep(0.05)  # be nice to GitHub

    hist_df = ishares_membership(snapshots)
    if hist_df.empty:
        warnings.warn("No constituent data parsed from riazarbi.")
        return None
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  riazarbi: {len(hist_df)} records ({n_dates} snapshots, "
              f"{n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


def _is_plain_symbol(t):
    """A US listing symbol as the holdings files write most of them (``AAPL``, ``BRK-B``).

    Not plain: a code with a marker or a digit (``AAPL*``, ``AG4``, ``8686``,
    ``BF/B``, ``KMI WS``), see ``ishares_membership``.
    """
    if not (t and 1 <= len(t) <= 5 and t[0].isalpha()):
        return False
    if "*" in t or " " in t or "/" in t or t.endswith("-"):
        return False
    return not (len(t) in (3, 4) and t[:-1].isalpha() and t[-1].isdigit())


def ishares_membership(snapshots: dict) -> pd.DataFrame:
    """``[date, ticker]`` membership from iShares IVV holdings files, ``{date: frame}``.

    Most rows carry the member's US symbol. Until 2014-02/04 about 18 large
    members per file carry another listing's code instead: ``AAPL*`` and
    ``WFC*`` (the Mexican listing), ``AG4`` (Allergan), ``DC7`` (Discover),
    ``8686`` (Aflac), ``0R01`` (Citigroup), and so on. Such a row is mapped
    by its ISIN to the US symbol the same files write for that ISIN, taking
    the file nearest in time (Allergan's ``AG4`` is ``AGN``, which the files
    use from 2014-03). A code whose ISIN the files never write with a US
    symbol is left out, as before: warrants (``KMI WS``), when-issued lines
    (``CC WI``), cash and futures, and a few members that left the index
    before the files switched (JDS Uniphase as ``UNS1``, Millipore as
    ``MIL-``). Some codes pass as plain symbols (``GEC``, ``MX4A``,
    ``T3W1``); ``config.SYMBOL_MOVES`` relabels the ones checked.
    """
    rows = []
    for date, frame in snapshots.items():
        column = next((c for c in ["symbol", "Symbol", "Ticker", "ticker"] if c in frame.columns),
                      None)
        if column is None:
            continue
        frame = frame[frame[column].notna()]
        tickers = frame[column].astype(str).map(_normalize_ticker)
        isin = frame["ISIN"].astype(str) if "ISIN" in frame.columns else pd.Series("", frame.index)
        equity = (frame["asset_class"].astype(str) == "Equity" if "asset_class" in frame.columns
                  else pd.Series(True, frame.index))
        rows.append(pd.DataFrame({"date": pd.Timestamp(date), "symbol": tickers.to_numpy(),
                                  "isin": isin.to_numpy(), "equity": equity.to_numpy()}))
    if not rows:
        return pd.DataFrame(columns=["date", "ticker"])
    rows = pd.concat(rows, ignore_index=True)
    rows["plain"] = rows["symbol"].map(_is_plain_symbol)

    # Where each ISIN appears under a US symbol, and the code rows to map.
    known = rows.loc[rows["plain"] & (rows["isin"].str.len() == 12), ["isin", "date", "symbol"]]
    codes = rows[~rows["plain"] & rows["equity"] & (rows["isin"].str.len() == 12)
                 & rows["symbol"].str.contains("[A-Z0-9]", regex=True)]
    mapped = codes.merge(known, on="isin", suffixes=("", "_us"))
    mapped["gap"] = (mapped["date"] - mapped["date_us"]).abs()
    mapped = mapped.sort_values("gap").drop_duplicates(["date", "symbol"])

    hist_df = pd.concat([rows.loc[rows["plain"], ["date", "symbol"]],
                         mapped[["date", "symbol_us"]].rename(columns={"symbol_us": "symbol"})])
    hist_df = hist_df.rename(columns={"symbol": "ticker"})
    hist_df["date"] = pd.to_datetime(hist_df["date"])
    return hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)


def extend_membership(hist: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """``hist`` with the rows of ``snapshots`` dated after its last snapshot appended.

    The GitHub sources stop when their maintainers stop (the history ended
    2026-03-17 while the index kept changing), and ``get_constituent_mask``
    then keeps using that last snapshot. Two things feed this, both
    ``[date, ticker]`` frames: today's Wikipedia list at each refresh
    (``current_snapshot``), and, on a re-download, the rows an earlier refresh
    appended, which the source does not have and would otherwise be lost.
    Rows at or before ``hist``'s last date are ignored: the source wins
    wherever it has an answer.
    """
    later = snapshots[snapshots["date"] > hist["date"].max()]
    if later.empty:
        return hist
    merged = pd.concat([hist, later[["date", "ticker"]]], ignore_index=True)
    return merged.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)


def current_snapshot(constituents: pd.DataFrame, today) -> pd.DataFrame:
    """Today's constituents list as one ``[date, ticker]`` membership snapshot."""
    return pd.DataFrame({"date": pd.Timestamp(today).normalize(),
                         "ticker": constituents["ticker"].to_numpy()})


def download_historical_constituents(data_dir: Path, verbose=True, max_age_days=30):
    """Download historical S&P 500 constituent snapshots.

    Tries hanshof/sp500_constituents first (daily, 1996-present), then falls back
    to riazarbi/sp500-scraper (monthly, 2006-present). Merges both if hanshof
    data ends before riazarbi (covers recent gap).

    Returns a DataFrame with columns [date, ticker] — one row per ticker-date pair.
    Caches to data_dir/sp500_historical_constituents.parquet.
    """
    cache_path = data_dir / "sp500_historical_constituents.parquet"
    if cache_path.exists():
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400
        if age_days <= max_age_days:
            if verbose:
                print(f"  Loading cached historical constituents from {cache_path.name} ({age_days:.0f}d old)")
            return pd.read_parquet(cache_path)
        if verbose:
            print(f"  Historical constituents stale ({age_days:.0f}d old, max {max_age_days}d) — re-downloading")

    # Try hanshof first (daily snapshots from 1996)
    hanshof = _download_hanshof_constituents(verbose=verbose)

    # Try riazarbi as supplement/fallback (monthly from 2006, more recent)
    riazarbi = _download_riazarbi_constituents(verbose=verbose)

    if hanshof is not None and riazarbi is not None:
        # Use hanshof as base; append riazarbi rows that extend beyond hanshof's end date
        hanshof_end = hanshof["date"].max()
        riazarbi_new = riazarbi[riazarbi["date"] > hanshof_end]
        if len(riazarbi_new) > 0:
            hist_df = pd.concat([hanshof, riazarbi_new], ignore_index=True)
            if verbose:
                print(f"  Merged: hanshof through {hanshof_end.date()}, "
                      f"riazarbi adds {riazarbi_new['date'].nunique()} snapshots after")
        else:
            hist_df = hanshof
    elif hanshof is not None:
        hist_df = hanshof
    elif riazarbi is not None:
        hist_df = riazarbi
    else:
        warnings.warn("Both constituent sources failed. Falling back to current constituents only.")
        return None

    hist_df = hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    if cache_path.exists():
        # Keep the snapshots earlier refreshes appended past the source's end.
        hist_df = extend_membership(hist_df, pd.read_parquet(cache_path))
    hist_df.to_parquet(cache_path)
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  Saved {len(hist_df)} records ({n_dates} snapshots, {n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


_stale_snapshot_warned: set = set()


def get_constituent_mask(date, universe, hist_constituents,
                         max_snapshot_age_days=90, stale_action="warn"):
    """Return boolean mask: True for tickers in S&P 500 at `date`.

    Finds the most recent snapshot date <= `date` and checks membership.

    Parameters
    ----------
    date : Timestamp — the date to check membership for
    universe : Index — ticker universe to mask against
    hist_constituents : DataFrame or None — historical constituent table (date, ticker)
    max_snapshot_age_days : int — if the nearest snapshot is older than this, the
        snapshot is considered stale and `stale_action` applies (default 90 days)
    stale_action : str — what to do when the snapshot is stale:
        "warn" (default): log a warning and use the stale snapshot anyway
        "fallback": return all-True mask (treat all tickers as members)

    Returns
    -------
    np.ndarray of bool, shape (len(universe),)
    """
    if hist_constituents is None:
        return np.ones(len(universe), dtype=bool)

    snap_dates = hist_constituents["date"].unique()
    valid = snap_dates[snap_dates <= date]
    if len(valid) == 0:
        return np.ones(len(universe), dtype=bool)

    nearest = valid.max()
    age_days = (pd.Timestamp(date) - pd.Timestamp(nearest)).days

    if age_days > max_snapshot_age_days:
        if stale_action == "fallback":
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Falling back to all-True mask.")
            return np.ones(len(universe), dtype=bool)
        else:
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Using stale snapshot — consider updating historical data.")

    members = set(hist_constituents.loc[hist_constituents["date"] == nearest, "ticker"])
    return np.array([t in members for t in universe], dtype=bool)


def _build_superset_tickers(current_tickers, hist_constituents, verbose=True):
    """Build union of current + all historical tickers."""
    current_set = set(current_tickers)
    hist_set = set(hist_constituents["ticker"].unique()) if hist_constituents is not None else set()
    superset = sorted(current_set | hist_set)
    if verbose:
        n_extra = len(superset) - len(current_set)
        print(f"  Superset universe: {len(superset)} tickers "
              f"({len(current_set)} current + {n_extra} historical-only)")
    return superset


