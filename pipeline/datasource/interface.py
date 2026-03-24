"""
PipelineData: source-agnostic data container.

This is the standard data interface consumed by estimators and the walk-forward loop.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .transforms import compute_returns, get_clean_universe


@dataclass
class PipelineData:
    """Source-agnostic data container for the pipeline.

    All estimators and the walk-forward loop receive this instead of raw dicts.
    """
    prices: pd.DataFrame                   # (T, N) adjusted close
    daily_ret: pd.DataFrame                # (T_d, N) daily returns
    weekly_ret: pd.DataFrame               # (T_w, N) weekly returns
    universe: pd.Index                     # clean ticker list
    macro: Optional[pd.DataFrame] = None   # optional macro series (VIX, etc.)
    constituents: Optional[pd.DataFrame] = None
    hist_constituents: Optional[pd.DataFrame] = None

    @classmethod
    def from_parquet_dir(
        cls,
        path: str,
        min_weeks: int = 156,
        max_missing: float = 0.20,
        min_price: float = 1.0,
        max_weekly_return: float = 1.0,
    ) -> "PipelineData":
        """Load from a directory of parquet files.

        Expected files: prices.parquet, returns_daily.parquet, returns_weekly.parquet.
        Optional: macro.parquet, constituents.parquet, sp500_historical_constituents.parquet.
        """
        d = Path(path)

        prices = pd.read_parquet(d / "prices.parquet")
        daily_ret = pd.read_parquet(d / "returns_daily.parquet")
        weekly_ret = pd.read_parquet(d / "returns_weekly.parquet")

        # Clip extreme returns
        if max_weekly_return < np.inf:
            weekly_ret = weekly_ret.clip(-max_weekly_return, max_weekly_return)

        universe = get_clean_universe(prices, weekly_ret, min_weeks, max_missing, min_price)

        macro = None
        macro_path = d / "macro.parquet"
        if macro_path.exists():
            macro = pd.read_parquet(macro_path)

        constituents = None
        const_path = d / "constituents.parquet"
        if const_path.exists():
            constituents = pd.read_parquet(const_path)

        hist_constituents = None
        hist_path = d / "sp500_historical_constituents.parquet"
        if hist_path.exists():
            hist_constituents = pd.read_parquet(hist_path)

        return cls(
            prices=prices,
            daily_ret=daily_ret,
            weekly_ret=weekly_ret,
            universe=universe,
            macro=macro,
            constituents=constituents,
            hist_constituents=hist_constituents,
        )

    @classmethod
    def from_sp500(
        cls,
        data_spec,
        output_dir: str,
        verbose: bool = True,
    ) -> "PipelineData":
        """Collect S&P 500 data and return PipelineData.

        Uses the existing data.py collector. data_spec is a DataSpec or dict
        with the relevant parameters.
        """
        from ..data import collect_data, load_data
        from ..config import DataConfig

        # Build DataConfig from spec
        if hasattr(data_spec, "start_date"):
            dc = DataConfig(
                start_date=data_spec.start_date,
                use_historical_constituents=data_spec.use_historical_constituents,
                min_price=data_spec.min_price,
                max_weekly_return=data_spec.max_weekly_return,
            )
            if data_spec.fred_api_key:
                dc.fred_api_key = data_spec.fred_api_key
            if data_spec.fred_series:
                dc.fred_series = data_spec.fred_series
        else:
            dc = DataConfig(**{k: v for k, v in data_spec.items()
                               if k in DataConfig.__dataclass_fields__})

        out = Path(output_dir)

        # Try loading first, collect if needed
        data_dir = out / "data"
        if (data_dir / "prices.parquet").exists():
            if verbose:
                print("Loading existing data...")
            d = load_data(out, dc)
        else:
            if verbose:
                print("Collecting S&P 500 data...")
            d = collect_data(dc, out, verbose=verbose)

        # Clip returns
        max_wr = getattr(data_spec, "max_weekly_return", dc.max_weekly_return)
        if max_wr < np.inf:
            d["weekly_ret"] = d["weekly_ret"].clip(-max_wr, max_wr)

        return cls(
            prices=d["prices"],
            daily_ret=d["daily_ret"],
            weekly_ret=d["weekly_ret"],
            universe=d["universe"],
            macro=d.get("macro"),
            constituents=d.get("constituents"),
            hist_constituents=d.get("hist_constituents"),
        )

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineData":
        """Create from an in-memory dict (same format as collect_data output).

        Required keys: prices, daily_ret, weekly_ret, universe.
        Optional keys: macro, constituents, hist_constituents.
        """
        return cls(
            prices=d["prices"],
            daily_ret=d["daily_ret"],
            weekly_ret=d["weekly_ret"],
            universe=d["universe"],
            macro=d.get("macro"),
            constituents=d.get("constituents"),
            hist_constituents=d.get("hist_constituents"),
        )
