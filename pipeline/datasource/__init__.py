"""
Source-agnostic data interface for the pipeline.

PipelineData is the standard container passed to covariance/return estimators
and the walk-forward loop. It can be constructed from:
  - A parquet directory (from_parquet_dir)
  - The S&P 500 data collector (from_sp500)
  - An in-memory dict (from_dict)
"""
from .interface import PipelineData
from .transforms import compute_returns, get_clean_universe

__all__ = [
    "PipelineData",
    "compute_returns",
    "get_clean_universe",
]
