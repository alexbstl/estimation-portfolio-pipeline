"""
IBKR rebalance script — Client Portal Gateway REST API.

Reads latest portfolio weights from the pipeline output, computes
target positions, and submits market orders via the CP Gateway.

Requires: Client Portal Gateway running (https://localhost:5001)
          and authenticated via browser.

Usage:
    python rebalance.py --weights-dir ../output/backtest_compare/experiment --strategy GE_1.25
    python rebalance.py --weights-dir ... --strategy ... --execute
    python rebalance.py --offline --weights-dir ... --strategy ...
    python rebalance.py --list-strategies --weights-dir ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import urllib3

# Suppress InsecureRequestWarning for self-signed cert
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "https://localhost:5001/v1/api"
MIN_ORDER_VALUE = 50.0    # skip orders smaller than $50


# ---------------------------------------------------------------------------
# Client Portal API
# ---------------------------------------------------------------------------

class IBKRClient:
    """Thin wrapper around the Client Portal Gateway REST API."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.verify = False  # self-signed cert
        self.account_id = None

    def _get(self, endpoint: str, **kwargs):
        r = self.session.get(f"{self.base_url}{endpoint}", **kwargs)
        r.raise_for_status()
        return r.json()

    def _post(self, endpoint: str, json_data=None, **kwargs):
        r = self.session.post(f"{self.base_url}{endpoint}", json=json_data, **kwargs)
        r.raise_for_status()
        return r.json()

    def check_auth(self) -> bool:
        try:
            status = self._get("/iserver/auth/status")
            return status.get("authenticated", False)
        except Exception:
            return False

    def tickle(self):
        """Keep session alive."""
        return self._post("/tickle")

    def get_accounts(self) -> list:
        return self._get("/portfolio/accounts")

    def get_account_id(self) -> str:
        if self.account_id is None:
            accounts = self.get_accounts()
            if not accounts:
                raise RuntimeError("No accounts found")
            self.account_id = accounts[0]["accountId"]
        return self.account_id

    def get_net_liquidation(self) -> float:
        acct = self.get_account_id()
        summary = self._get(f"/portfolio/{acct}/summary")
        return float(summary["netliquidation"]["amount"])

    def get_positions(self) -> dict:
        """Returns {ticker: shares}."""
        acct = self.get_account_id()
        # Page through positions (API returns up to 100 per call)
        positions = {}
        page = 0
        while True:
            data = self._get(f"/portfolio/{acct}/positions/{page}")
            if not data:
                break
            for pos in data:
                ticker = pos.get("ticker", pos.get("contractDesc", ""))
                # IBKR tickers may have exchange suffix, strip it
                if " " in ticker:
                    ticker = ticker.split()[0]
                positions[ticker] = float(pos.get("position", 0))
            page += 1
            if len(data) < 100:
                break
        return positions

    def search_contract(self, ticker: str) -> int:
        """Search for a stock contract, return conId."""
        results = self._get(f"/iserver/secdef/search", params={"symbol": ticker})
        if not results:
            return None
        # Find US stock
        for r in results:
            desc = (r.get("description") or "").upper()
            sections = r.get("sections", [])
            for s in sections:
                if s.get("secType") == "STK":
                    return int(r["conid"])
            if "conid" in r:
                return int(r["conid"])
        return int(results[0]["conid"]) if results and "conid" in results[0] else None

    def get_market_data_snapshot(self, conids: list) -> dict:
        """Get snapshot prices for a list of conIds.

        Returns {conid: price}.
        """
        prices = {}
        # Request in batches of 50
        for i in range(0, len(conids), 50):
            batch = conids[i:i+50]
            conid_str = ",".join(str(c) for c in batch)
            # First call triggers subscription, subsequent calls get data
            self._get(f"/iserver/marketdata/snapshot",
                      params={"conids": conid_str, "fields": "31,84,86"})
            time.sleep(2)
            # May need a few attempts for data to populate
            for attempt in range(3):
                data = self._get(f"/iserver/marketdata/snapshot",
                                 params={"conids": conid_str, "fields": "31,84,86"})
                for item in data:
                    cid = item.get("conid")
                    if cid and int(cid) in prices:
                        continue
                    # Try fields: 31=last, 84=bid, 86=ask
                    for field in ("31", "84", "86"):
                        raw = item.get(field)
                        if raw and cid:
                            price = self._parse_price(raw)
                            if price:
                                prices[int(cid)] = price
                                break
                if len(prices) >= len(batch) + i:
                    break
                time.sleep(1)
        return prices

    @staticmethod
    def _parse_price(raw) -> float:
        """Parse IBKR price field (may have letter prefix like 'C252.89')."""
        s = str(raw).replace(",", "")
        # Strip leading non-numeric characters (e.g., 'C', 'H', 'L')
        while s and not (s[0].isdigit() or s[0] in '.-'):
            s = s[1:]
        try:
            return float(s)
        except (ValueError, TypeError):
            return None

    def place_order(self, conid: int, side: str, quantity: float, order_type: str = "MKT"):
        """Place an order. Returns order reply."""
        acct = self.get_account_id()
        order = {
            "conid": conid,
            "orderType": order_type,
            "side": side,
            "quantity": abs(quantity),
            "tif": "DAY",
        }
        # Submit order
        reply = self._post(f"/iserver/account/{acct}/orders", json_data={"orders": [order]})
        # Handle confirmation prompts
        if isinstance(reply, list) and reply and "id" in reply[0]:
            # Need to confirm
            confirm_id = reply[0]["id"]
            reply = self._post(f"/iserver/reply/{confirm_id}", json_data={"confirmed": True})
        return reply


# ---------------------------------------------------------------------------
# Weight loading (same as before)
# ---------------------------------------------------------------------------

def find_latest_weights(base_dir: Path, strategy: str = None) -> pd.Series:
    """Find and load the most recent OOS weights from pipeline output."""
    if strategy:
        candidates = list(base_dir.glob(f"{strategy}/backtest/oos_weights.parquet"))
        if not candidates:
            candidates = list(base_dir.glob(f"*{strategy}*/backtest/oos_weights.parquet"))
    else:
        candidates = list(base_dir.glob("*/backtest/oos_weights.parquet"))

    if not candidates:
        raise FileNotFoundError(f"No oos_weights.parquet found under {base_dir}"
                                + (f" for strategy '{strategy}'" if strategy else ""))

    latest_file = max(candidates, key=lambda p: p.stat().st_mtime)
    print(f"Loading weights from: {latest_file}")

    weights_df = pd.read_parquet(latest_file)
    latest = weights_df.iloc[-1]
    latest = latest[latest.abs() > 1e-8].dropna()
    print(f"  Date: {weights_df.index[-1]}")
    print(f"  Non-zero positions: {len(latest)}")
    return latest


# ---------------------------------------------------------------------------
# Order computation
# ---------------------------------------------------------------------------

def compute_orders(target_weights: pd.Series, account_value: float,
                   current_positions: dict, prices: dict,
                   min_order_value: float = MIN_ORDER_VALUE) -> list:
    """Compute orders needed to reach target weights.

    prices: {ticker: price}
    Returns list of order dicts.
    """
    orders = []
    all_tickers = set(target_weights.index) | set(current_positions.keys())

    for ticker in sorted(all_tickers):
        weight = target_weights.get(ticker, 0.0)
        target_value = weight * account_value
        price = prices.get(ticker)

        if price is None or price < 0.01:
            if abs(weight) > 1e-8:
                print(f"  WARNING: no price for {ticker}, skipping")
            continue

        target_shares = target_value / price
        current_shares = current_positions.get(ticker, 0.0)
        delta = round(target_shares - current_shares, 2)

        if abs(delta * price) < min_order_value:
            continue

        orders.append({
            "ticker": ticker,
            "target_shares": round(target_shares, 2),
            "current_shares": current_shares,
            "delta_shares": delta,
            "side": "BUY" if delta > 0 else "SELL",
            "value": abs(delta * price),
        })

    # Sells first (free up capital), then buys
    orders.sort(key=lambda o: (o["side"] == "BUY", -o["value"]))
    return orders


def print_orders(orders: list, dry_run: bool = True):
    """Print order summary."""
    print(f"\n{'='*60}")
    print(f"{'DRY RUN' if dry_run else 'EXECUTING'}: {len(orders)} orders")
    print(f"{'='*60}")
    print(f"{'Side':<5} {'Ticker':<8} {'Shares':>10} {'Value':>10}")
    print("-" * 40)

    total_buy = total_sell = 0
    n_buy = n_sell = 0
    for o in orders:
        print(f"{o['side']:<5} {o['ticker']:<8} {o['delta_shares']:>+10.2f} ${o['value']:>9,.0f}")
        if o["side"] == "BUY":
            total_buy += o["value"]
            n_buy += 1
        else:
            total_sell += o["value"]
            n_sell += 1

    print("-" * 40)
    print(f"BUY:  {n_buy} orders, ${total_buy:,.0f}")
    print(f"SELL: {n_sell} orders, ${total_sell:,.0f}")
    print(f"Net:  ${total_buy - total_sell:,.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="IBKR portfolio rebalance (Client Portal API)")
    parser.add_argument("--weights", type=Path, default=None,
                        help="Direct path to oos_weights.parquet")
    parser.add_argument("--weights-dir", type=Path, default=None,
                        help="Base directory to search for weights")
    parser.add_argument("--strategy", type=str, default=None,
                        help="Strategy subdirectory name")
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL,
                        help=f"Client Portal Gateway URL (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--execute", action="store_true",
                        help="Submit orders (default: dry run)")
    parser.add_argument("--offline", action="store_true",
                        help="Show target portfolio without connecting")
    parser.add_argument("--account-value", type=float, default=1_000_000,
                        help="Account value for offline mode (default: 1M)")
    parser.add_argument("--list-strategies", action="store_true",
                        help="List available strategies and exit")
    parser.add_argument("--min-order", type=float, default=MIN_ORDER_VALUE,
                        help=f"Skip orders below this $ amount (default: {MIN_ORDER_VALUE})")
    args = parser.parse_args()

    # List strategies
    if args.list_strategies:
        if not args.weights_dir:
            parser.error("--weights-dir is required with --list-strategies")
        candidates = sorted(args.weights_dir.glob("*/backtest/oos_weights.parquet"))
        if not candidates:
            print(f"No strategies found under {args.weights_dir}")
        else:
            print(f"Available strategies ({args.weights_dir}):\n")
            for p in candidates:
                name = p.parent.parent.name
                w = pd.read_parquet(p)
                n_pos = (w.iloc[-1].abs() > 1e-8).sum()
                print(f"  {name:<40s}  {len(w)} steps, {n_pos} positions, last={w.index[-1].date()}")
        return

    # Load target weights
    if not args.weights and not args.weights_dir:
        parser.error("Either --weights or --weights-dir is required")
    if args.weights:
        weights_df = pd.read_parquet(args.weights)
        target_weights = weights_df.iloc[-1]
        target_weights = target_weights[target_weights.abs() > 1e-8].dropna()
    else:
        target_weights = find_latest_weights(args.weights_dir, strategy=args.strategy)

    # Print target summary
    n_long = (target_weights > 1e-8).sum()
    n_short = (target_weights < -1e-8).sum()
    long_pct = target_weights[target_weights > 0].sum() * 100
    short_pct = target_weights[target_weights < 0].sum() * 100

    print(f"\nTarget portfolio: {n_long} long, {n_short} short ({len(target_weights)} total)")
    print(f"  Net exposure:   {target_weights.sum()*100:.1f}%")
    print(f"  Gross exposure: {target_weights.abs().sum()*100:.1f}%")
    print(f"  Long:  {long_pct:+.1f}%   Short: {short_pct:+.1f}%")
    print(f"\n  Top 10 longs:")
    for ticker, w in target_weights.nlargest(10).items():
        print(f"    {ticker:<8} {w:+.4f}")
    if n_short > 0:
        print(f"\n  Top 10 shorts:")
        for ticker, w in target_weights.nsmallest(min(10, n_short)).items():
            print(f"    {ticker:<8} {w:+.4f}")

    if args.offline:
        acct_val = args.account_value
        print(f"\n  Offline mode — account value: ${acct_val:,.0f}")
        print(f"  Long:  ${long_pct/100 * acct_val:,.0f}")
        if n_short > 0:
            print(f"  Short: ${short_pct/100 * acct_val:,.0f}")
        return

    # Connect to Client Portal Gateway
    client = IBKRClient(args.base_url)
    if not client.check_auth():
        print("ERROR: Not authenticated. Log in at the Client Portal Gateway in your browser.")
        sys.exit(1)

    acct_id = client.get_account_id()
    acct_value = client.get_net_liquidation()
    print(f"\nConnected: account={acct_id}, net liq=${acct_value:,.0f}")

    # Current positions
    current = client.get_positions()
    print(f"Current positions: {len(current)}")

    # Resolve tickers to conIds and get prices
    all_tickers = list(set(target_weights.index) | set(current.keys()))
    print(f"\nResolving {len(all_tickers)} tickers...")
    ticker_to_conid = {}
    for ticker in all_tickers:
        conid = client.search_contract(ticker)
        if conid:
            ticker_to_conid[ticker] = conid
        else:
            print(f"  WARNING: could not resolve {ticker}")
        time.sleep(0.1)  # rate limit

    print(f"  Resolved {len(ticker_to_conid)}/{len(all_tickers)}")

    # Get prices
    conid_to_ticker = {v: k for k, v in ticker_to_conid.items()}
    conids = list(ticker_to_conid.values())
    print(f"Fetching prices...")
    raw_prices = client.get_market_data_snapshot(conids)
    prices = {conid_to_ticker[cid]: p for cid, p in raw_prices.items() if cid in conid_to_ticker}
    print(f"  Got prices for {len(prices)}/{len(all_tickers)}")

    # Compute orders
    orders = compute_orders(target_weights, acct_value, current, prices,
                            min_order_value=args.min_order)
    print_orders(orders, dry_run=not args.execute)

    if not args.execute:
        print("\nDry run — add --execute to submit orders.")
        return

    # Execute orders
    print("\nSubmitting orders...")
    results = []
    for o in orders:
        conid = ticker_to_conid.get(o["ticker"])
        if not conid:
            print(f"  SKIP {o['ticker']}: no conId")
            continue
        try:
            reply = client.place_order(conid, o["side"], abs(o["delta_shares"]))
            status = "OK" if reply else "UNKNOWN"
            if isinstance(reply, list) and reply:
                status = reply[0].get("order_status", reply[0].get("message", "submitted"))
            print(f"  {o['side']:<5} {abs(o['delta_shares']):>8.2f} {o['ticker']:<8} -> {status}")
            results.append((o["ticker"], status))
        except Exception as e:
            print(f"  {o['side']:<5} {abs(o['delta_shares']):>8.2f} {o['ticker']:<8} -> ERROR: {e}")
            results.append((o["ticker"], f"ERROR: {e}"))
        time.sleep(0.2)  # rate limit between orders

    ok = sum(1 for _, s in results if "ERROR" not in s)
    print(f"\nSubmitted: {ok}/{len(results)} orders")


if __name__ == "__main__":
    main()
