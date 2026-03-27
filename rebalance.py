"""
Portfolio rebalancer — compute trades needed to match target weights.

Usage:
    # First time (no existing holdings), default strategy:
    python rebalance.py --cash 500

    # Pick a strategy from experiment output:
    python rebalance.py --cash 500 --strategy "RA18"

    # List available strategies:
    python rebalance.py --list

    # Subsequent rebalances (reads holdings from holdings.json):
    python rebalance.py --cash 0

    # After adding more cash:
    python rebalance.py --cash 200

    # Re-run experiment first, then rebalance:
    python rebalance.py --cash 0 --refresh --spec specs/example_experiment.yaml

    # Show only positions > $5:
    python rebalance.py --cash 500 --min-trade 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
COMPARE_DIR = OUTPUT / "backtest_compare"
HOLDINGS_FILE = ROOT / "holdings.json"


def _label_to_dirname(label: str) -> str:
    """Match run_experiment.py naming convention."""
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("=", "").replace("\u2083", "3").replace("\u03bc", "mu"))


def list_strategies():
    """List available strategies from backtest_compare output."""
    if not COMPARE_DIR.exists():
        print(f"No results found at {COMPARE_DIR}/")
        print("Run: python run_experiment.py specs/example_experiment.yaml")
        return []
    strategies = []
    for d in sorted(COMPARE_DIR.iterdir()):
        pq = d / "backtest" / "oos_weights.parquet"
        if d.is_dir() and pq.exists():
            strategies.append(d.name)
    return strategies


def load_target_weights(strategy: str = None):
    """Load latest OOS weights from the backtest.

    If strategy is given, loads from backtest_compare/<strategy>/backtest/.
    Otherwise falls back to output/backtest/ (single-strategy run scripts).
    """
    if strategy:
        dirname = _label_to_dirname(strategy)
        weights_path = COMPARE_DIR / dirname / "backtest" / "oos_weights.parquet"
        if not weights_path.exists():
            # Try exact dirname in case user passed the directory name
            weights_path = COMPARE_DIR / strategy / "backtest" / "oos_weights.parquet"
        if not weights_path.exists():
            available = list_strategies()
            print(f"Strategy '{strategy}' not found.")
            if available:
                print(f"Available strategies:")
                for s in available:
                    print(f"  {s}")
            sys.exit(1)
    else:
        weights_path = OUTPUT / "backtest" / "oos_weights.parquet"
        if not weights_path.exists():
            # Try first strategy in comparison output
            available = list_strategies()
            if available:
                weights_path = COMPARE_DIR / available[0] / "backtest" / "oos_weights.parquet"
                print(f"No single-run backtest found, using: {available[0]}")
            else:
                print("No backtest weights found. Run a backtest first.")
                sys.exit(1)

    w = pd.read_parquet(weights_path)
    latest = w.iloc[-1]
    date = w.index[-1]
    return latest[latest.abs() > 1e-8], date


def load_prices():
    """Load latest available prices."""
    p = pd.read_parquet(OUTPUT / "data" / "prices.parquet")
    latest = p.iloc[-1].dropna()
    return latest, p.index[-1]


def load_holdings():
    """Load current holdings from holdings.json. Returns (shares_dict, cash)."""
    if not HOLDINGS_FILE.exists():
        return {}, 0.0
    with open(HOLDINGS_FILE) as f:
        h = json.load(f)
    return h.get("shares", {}), h.get("cash", 0.0)


def save_holdings(shares: dict, cash: float, price_date):
    """Save current holdings to holdings.json."""
    with open(HOLDINGS_FILE, "w") as f:
        json.dump({
            "shares": {k: v for k, v in shares.items() if abs(v) > 1e-8},
            "cash": round(cash, 2),
            "last_updated": str(price_date),
        }, f, indent=2)


def compute_trades(target_weights, prices, current_shares, total_cash,
                   fractional=True, min_trade=0.0):
    """
    Compute trades to move from current holdings to target weights.

    Parameters
    ----------
    target_weights : Series — ticker -> weight (sums to 1)
    prices : Series — ticker -> latest price
    current_shares : dict — ticker -> shares held
    total_cash : float — new cash to invest (added to portfolio value)
    fractional : bool — if False, round to whole shares
    min_trade : float — skip trades below this dollar amount

    Returns
    -------
    trades : DataFrame with columns [ticker, price, current_shares, current_value,
             target_weight, target_value, target_shares, trade_shares, trade_value]
    summary : dict with portfolio stats
    """
    # Universe: tickers in both target weights and prices
    common = target_weights.index.intersection(prices.index)
    missing = target_weights.index.difference(prices.index)
    if len(missing) > 0:
        print(f"  Warning: {len(missing)} tickers in target but no price data: "
              f"{list(missing[:5])}...")

    target_weights = target_weights[common]
    # Renormalize after dropping missing tickers (preserves long/short ratio)
    wt_sum = target_weights.sum()
    if abs(wt_sum) > 1e-8:
        target_weights = target_weights / wt_sum

    # Current portfolio value
    current_value = sum(
        current_shares.get(t, 0) * prices.get(t, 0) for t in common
    )
    # Value of positions in tickers NOT in new target (will be sold)
    liquidation_value = sum(
        current_shares.get(t, 0) * prices.get(t, 0)
        for t in current_shares if t not in common
    )
    total_portfolio = current_value + liquidation_value + total_cash

    if total_portfolio <= 0:
        print("Error: total portfolio value is $0 or negative.")
        sys.exit(1)

    rows = []
    for ticker in sorted(common):
        price = prices[ticker]
        cur_sh = current_shares.get(ticker, 0.0)
        cur_val = cur_sh * price
        tgt_wt = target_weights[ticker]
        tgt_val = tgt_wt * total_portfolio
        tgt_sh = tgt_val / price if price > 0 else 0

        if not fractional:
            tgt_sh = int(tgt_sh)  # floor to whole shares
            tgt_val = tgt_sh * price

        trade_sh = tgt_sh - cur_sh
        trade_val = trade_sh * price

        rows.append({
            "ticker": ticker,
            "price": round(price, 2),
            "cur_shares": round(cur_sh, 4),
            "cur_value": round(cur_val, 2),
            "tgt_weight": round(tgt_wt, 4),
            "tgt_value": round(tgt_val, 2),
            "tgt_shares": round(tgt_sh, 4),
            "trade_shares": round(trade_sh, 4),
            "trade_value": round(trade_val, 2),
        })

    # Add sells for tickers not in new target
    for ticker in current_shares:
        if ticker not in common and current_shares[ticker] != 0:
            price = prices.get(ticker, 0)
            cur_sh = current_shares[ticker]
            rows.append({
                "ticker": ticker,
                "price": round(price, 2),
                "cur_shares": round(cur_sh, 4),
                "cur_value": round(cur_sh * price, 2),
                "tgt_weight": 0.0,
                "tgt_value": 0.0,
                "tgt_shares": 0.0,
                "trade_shares": round(-cur_sh, 4),
                "trade_value": round(-cur_sh * price, 2),
            })

    trades = pd.DataFrame(rows)

    # Filter by min trade size
    if min_trade > 0:
        trades = trades[trades["trade_value"].abs() >= min_trade]

    trades = trades.sort_values("trade_value", ascending=False, key=abs)

    # Summary
    total_buy = trades[trades["trade_value"] > 0]["trade_value"].sum()
    total_sell = trades[trades["trade_value"] < 0]["trade_value"].sum()
    n_long = (trades["tgt_shares"] > 1e-8).sum()
    n_short = (trades["tgt_shares"] < -1e-8).sum()
    long_exposure = trades[trades["tgt_value"] > 0]["tgt_value"].sum()
    short_exposure = trades[trades["tgt_value"] < 0]["tgt_value"].sum()
    gross_exposure = long_exposure - short_exposure

    summary = {
        "total_portfolio_value": round(total_portfolio, 2),
        "new_cash": round(total_cash, 2),
        "existing_value": round(current_value + liquidation_value, 2),
        "n_long": n_long,
        "n_short": n_short,
        "n_target_positions": n_long + n_short,
        "n_trades": len(trades[trades["trade_value"].abs() > 0.01]),
        "long_exposure": round(long_exposure, 2),
        "short_exposure": round(short_exposure, 2),
        "gross_exposure_pct": round(gross_exposure / total_portfolio * 100, 1) if total_portfolio > 0 else 0,
        "total_buys": round(total_buy, 2),
        "total_sells": round(total_sell, 2),
        "net_flow": round(total_buy + total_sell, 2),
        "residual_cash": round(total_cash - (total_buy + total_sell), 2),
    }

    return trades, summary


def main():
    parser = argparse.ArgumentParser(description="Rebalance portfolio to target weights")
    parser.add_argument("--cash", type=float, default=0.0,
                        help="New cash to add ($)")
    parser.add_argument("--strategy", type=str, default=None,
                        help="Strategy name from experiment output (e.g. 'RA18')")
    parser.add_argument("--weights-dir", type=str, default=None,
                        help="Path to directory containing backtest/oos_weights.parquet")
    parser.add_argument("--list", action="store_true",
                        help="List available strategies and exit")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-run experiment before rebalancing")
    parser.add_argument("--spec", type=str, default="specs/example_experiment.yaml",
                        help="Spec file for --refresh (default: specs/example_experiment.yaml)")
    parser.add_argument("--min-trade", type=float, default=0.0,
                        help="Skip trades below this $ amount")
    parser.add_argument("--whole-shares", action="store_true",
                        help="Round to whole shares (no fractional)")
    parser.add_argument("--execute", action="store_true",
                        help="Save new holdings to holdings.json (dry-run by default)")
    parser.add_argument("--top", type=int, default=30,
                        help="Show top N trades (default 30, 0=all)")
    args = parser.parse_args()

    if args.list:
        available = list_strategies()
        if available:
            print(f"Available strategies ({len(available)}):")
            for s in available:
                print(f"  {s}")
        return

    # Optionally refresh via run_experiment.py
    if args.refresh:
        import subprocess
        cmd = [sys.executable, "run_experiment.py",
               args.spec, "--force-backtest"]
        print(f"Refreshing: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print()

    # Load data
    if args.weights_dir:
        wpath = Path(args.weights_dir) / "backtest" / "oos_weights.parquet"
        if not wpath.exists():
            wpath = Path(args.weights_dir) / "oos_weights.parquet"
        if not wpath.exists():
            print(f"No weights found at {args.weights_dir}")
            sys.exit(1)
        w = pd.read_parquet(wpath)
        latest = w.iloc[-1]
        target_weights, weight_date = latest[latest.abs() > 1e-8], w.index[-1]
    else:
        target_weights, weight_date = load_target_weights(args.strategy)
    prices, price_date = load_prices()
    current_shares, existing_cash = load_holdings()

    total_new_cash = args.cash + existing_cash

    print(f"═══ Portfolio Rebalancer ═══")
    print(f"  Strategy:            {args.strategy or '(default)'}")
    print(f"  Target weights date: {weight_date.date()}")
    print(f"  Price date:          {price_date.date()}")
    print(f"  Target positions:    {len(target_weights)}")
    print(f"  Existing holdings:   {len(current_shares)} positions")
    print(f"  Existing cash:       ${existing_cash:,.2f}")
    print(f"  New cash:            ${args.cash:,.2f}")
    print(f"  Total to invest:     ${total_new_cash:,.2f}")
    print()

    trades, summary = compute_trades(
        target_weights, prices, current_shares, total_new_cash,
        fractional=not args.whole_shares,
        min_trade=args.min_trade,
    )

    # Print summary
    print(f"── Summary ──")
    print(f"  Portfolio value:  ${summary['total_portfolio_value']:,.2f}")
    print(f"  Positions:        {summary['n_long']} long, {summary['n_short']} short ({summary['n_target_positions']} total)")
    if summary['n_short'] > 0:
        print(f"  Long exposure:    ${summary['long_exposure']:,.2f}")
        print(f"  Short exposure:   ${summary['short_exposure']:,.2f}")
        print(f"  Gross exposure:   {summary['gross_exposure_pct']:.1f}%")
    print(f"  Trades:           {summary['n_trades']}")
    print(f"  Total buys:       ${summary['total_buys']:,.2f}")
    print(f"  Total sells:      ${summary['total_sells']:,.2f}")
    print(f"  Residual cash:    ${summary['residual_cash']:,.2f}")
    print()

    # Print trades
    if len(trades) == 0:
        print("No trades needed.")
        return

    display = trades[trades["trade_value"].abs() > 0.01].copy()
    if args.top > 0 and len(display) > args.top:
        print(f"── Top {args.top} trades (of {len(display)}) ──")
        display = display.head(args.top)
    else:
        print(f"── All {len(display)} trades ──")

    # Format for display
    fmt = display[["ticker", "price", "trade_shares", "trade_value", "tgt_weight"]].copy()
    fmt["tgt_weight"] = (fmt["tgt_weight"] * 100).round(2).astype(str) + "%"
    fmt["trade_value"] = fmt["trade_value"].apply(lambda x: f"${x:+,.2f}")
    fmt["trade_shares"] = fmt["trade_shares"].apply(lambda x: f"{x:+.4f}")
    fmt["price"] = fmt["price"].apply(lambda x: f"${x:,.2f}")
    print(fmt.to_string(index=False))

    # Execute (save new holdings)
    if args.execute:
        print()
        new_shares = {}
        all_trades = compute_trades(
            target_weights, prices, current_shares, total_new_cash,
            fractional=not args.whole_shares, min_trade=0,
        )[0]
        for _, row in all_trades.iterrows():
            if abs(row["tgt_shares"]) > 1e-8:
                new_shares[row["ticker"]] = row["tgt_shares"]
        residual = summary["residual_cash"]
        save_holdings(new_shares, residual, price_date)
        print(f"Holdings saved to {HOLDINGS_FILE}")
        print(f"  {len(new_shares)} positions, ${residual:,.2f} cash")
    else:
        print(f"\nDry run — add --execute to save holdings to {HOLDINGS_FILE.name}")


if __name__ == "__main__":
    main()
