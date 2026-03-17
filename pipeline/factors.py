"""
Factor construction: sector factors, PCA with JSE shrinkage, macro factors.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# jse_shrinkage lives in the parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jse_shrinkage import shrink_and_project

from .config import PipelineConfig


def _build_sector_factors(ret, constituents, universe):
    sector_map = constituents.set_index("ticker")["sector"]
    sector_map = sector_map[sector_map.index.isin(universe)]
    sectors = sorted(sector_map.unique())

    sector_returns = pd.DataFrame(index=ret.index, columns=sectors, dtype=float)
    for sector in sectors:
        tickers_in_sector = sector_map[sector_map == sector].index.intersection(universe)
        sector_returns[sector] = ret[tickers_in_sector].mean(axis=1)

    sector_returns.columns = [s.replace(" ", "_").lower() for s in sector_returns.columns]
    return sector_returns


def _build_macro_factors(macro, ret_index):
    macro_weekly = (
        macro
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
    )
    macro_aligned = macro_weekly.reindex(ret_index).ffill()
    macro_factors = macro_aligned.diff().dropna()
    macro_factors.columns = [f"macro_{c}" for c in macro_factors.columns]
    macro_factors = macro_factors.reindex(ret_index).dropna()
    return macro_factors


def construct_factors(cfg: PipelineConfig, data: dict, output_dir: Path):
    """
    Build sector, PCA, and macro factors.

    Returns dict with keys: sector_factors, pca_factors, pca_loadings,
                            macro_factors, pca_object, cumvar
    """
    factor_dir = output_dir / "factors"
    factor_dir.mkdir(parents=True, exist_ok=True)
    verbose = cfg.verbose
    shrinkage_cfg = cfg.shrinkage.to_dict()
    fc = cfg.factors

    universe = data["universe"]
    ret = data["weekly_ret"][universe].copy()
    ret = ret.dropna(thresh=int(0.95 * len(universe)))

    # --- Sector factors ---
    if verbose:
        print("Building sector factors...")
    sector_factors = _build_sector_factors(ret, data["constituents"], universe)
    sector_factors.to_parquet(factor_dir / "sector_factors.parquet")
    if verbose:
        print(f"  Sector factor matrix: {sector_factors.shape}")

    # --- PCA ---
    if verbose:
        print("Building statistical factors (PCA)...")
    ret_filled = ret.fillna(0)
    ret_demeaned = ret_filled - ret_filled.mean(axis=0)

    pca = PCA()
    pca.fit(ret_demeaned)
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    factors_fixed = None
    factors_var = None
    shrunk_components_fixed = None

    if fc.selection in ("fixed", "both"):
        k_fixed = fc.n_factors
        if verbose:
            print(f"  Applying JSE shrinkage to fixed k={k_fixed} factors...")
        scores_fixed, shrunk_components_fixed, coeffs_fixed = shrink_and_project(
            ret_demeaned, pca, k_fixed, cfg=shrinkage_cfg, verbose=verbose
        )
        factors_fixed = pd.DataFrame(
            scores_fixed, index=ret.index,
            columns=[f"PC{i+1}" for i in range(k_fixed)]
        )
        factors_fixed.to_parquet(factor_dir / "pca_factors_fixed.parquet")
        if verbose:
            print(f"  Fixed k={k_fixed} factors explain {cumvar[k_fixed-1]*100:.1f}% of variance")

    if fc.selection in ("variance", "both"):
        k_var = int(np.argmax(cumvar >= fc.var_threshold)) + 1
        scores_var, shrunk_components_var, coeffs_var = shrink_and_project(
            ret_demeaned, pca, k_var, cfg=shrinkage_cfg, verbose=verbose
        )
        factors_var = pd.DataFrame(
            scores_var, index=ret.index,
            columns=[f"PC{i+1}" for i in range(k_var)]
        )
        factors_var.to_parquet(factor_dir / "pca_factors_variance.parquet")
        if verbose:
            print(f"  Variance threshold {fc.var_threshold*100:.0f}%: k={k_var} factors")

    # Loadings
    if fc.selection in ("fixed", "both") and shrunk_components_fixed is not None:
        loadings = pd.DataFrame(
            shrunk_components_fixed.T, index=universe,
            columns=[f"PC{i+1}" for i in range(fc.n_factors)]
        )
    else:
        loadings = pd.DataFrame(
            pca.components_.T, index=universe,
            columns=[f"PC{i+1}" for i in range(len(universe))]
        )
    loadings.to_parquet(factor_dir / "pca_loadings.parquet")

    # --- Macro factors ---
    if verbose:
        print("Building macro factors...")
    macro_factors = _build_macro_factors(data["macro"], ret.index)
    macro_factors.to_parquet(factor_dir / "macro_factors.parquet")
    if verbose:
        print(f"  Macro factor matrix: {macro_factors.shape}")

    # Use fixed factors as the primary PCA factors
    pca_factors = factors_fixed if factors_fixed is not None else factors_var

    # --- Plots ---
    if cfg.save_plots:
        _plot_factor_diagnostics(pca, cumvar, fc, loadings, sector_factors, factor_dir)

    return {
        "sector_factors": sector_factors,
        "pca_factors": pca_factors,
        "pca_factors_var": factors_var,
        "pca_loadings": loadings,
        "macro_factors": macro_factors,
        "pca_object": pca,
        "cumvar": cumvar,
        "ret_demeaned": ret_demeaned,
    }


def _plot_factor_diagnostics(pca, cumvar, fc, loadings, sector_factors, factor_dir):
    # Scree plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    n_show = min(30, len(pca.explained_variance_ratio_))
    axes[0].bar(range(1, n_show + 1), pca.explained_variance_ratio_[:n_show] * 100, alpha=0.7)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title("Scree Plot")
    axes[0].axvline(x=fc.n_factors, color="red", linestyle="--", label=f"k={fc.n_factors}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    n_cum = min(100, len(cumvar))
    axes[1].plot(range(1, n_cum + 1), cumvar[:n_cum] * 100, linewidth=2)
    axes[1].axhline(y=fc.var_threshold * 100, color="red", linestyle="--",
                    label=f"{fc.var_threshold*100:.0f}% threshold")
    axes[1].axvline(x=fc.n_factors, color="orange", linestyle="--",
                    label=f"k={fc.n_factors} ({cumvar[fc.n_factors-1]*100:.1f}%)")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title("Cumulative Explained Variance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(factor_dir / "pca_scree.png", dpi=150)
    plt.close()

    # Sector correlation
    fig, ax = plt.subplots(figsize=(10, 8))
    sector_corr = sector_factors.corr()
    im = ax.imshow(sector_corr, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(sector_corr)))
    ax.set_yticks(range(len(sector_corr)))
    ax.set_xticklabels(sector_corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sector_corr.columns, fontsize=8)
    plt.colorbar(im, ax=ax)
    ax.set_title("Sector Factor Correlation Matrix")
    plt.tight_layout()
    plt.savefig(factor_dir / "sector_correlation.png", dpi=150)
    plt.close()

    # PC1 loadings
    if "PC1" in loadings.columns:
        pc1 = loadings["PC1"].sort_values()
        fig, ax = plt.subplots(figsize=(12, 4))
        pc1.plot(kind="bar", ax=ax, width=0.8,
                 color=["red" if x < 0 else "green" for x in pc1])
        ax.set_title("PC1 Loadings by Stock")
        ax.set_xticks([])
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(factor_dir / "pc1_loadings.png", dpi=150)
        plt.close()