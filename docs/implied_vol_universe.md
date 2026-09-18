# Implied-volatility universe

ETF underlyings whose option chains give a per-factor implied-volatility signal for the
characteristic risk model (`factor_cov: vix` per-factor gammas, and the planned sector
implied-vol regressors). Primary first: option liquidity decides how clean the 30-day ATM
implied vol is. Sources: a daily snapshotter from yfinance chains (current only), a
Databento OPRA pull (daily OHLCV / end-of-day statistics per contract by parent symbol,
2014 onward), or the owner's own options-chain archive (possibly to 2024).

| Factor | Primary | Secondary | Notes |
| --- | --- | --- | --- |
| Market | SPY | IVV, VOO | SPY alone suffices; VIX on FRED is the index equivalent |
| Size | IWM | IJR, MDY | Russell 2000 / S&P 600 / mid-cap; RVX on FRED |
| Growth / tech tilt | QQQ | | VXN on FRED |
| Momentum | MTUM | | style ETF |
| Low volatility | USMV | SPLV | for the volatility style factor |
| Value | VLUE | IWD | IWF for the growth leg |
| Technology | XLK | VGT, IYW | |
| Financials | XLF | VFH, KRE | KRE isolates regional banks |
| Health Care | XLV | VHT, XBI | XBI for biotech |
| Energy | XLE | VDE, XOP | XOP for E&P; OVX on FRED |
| Industrials | XLI | VIS, IYJ | |
| Consumer Discretionary | XLY | VCR, IYC | |
| Consumer Staples | XLP | VDC, IYK | |
| Utilities | XLU | VPU, IDU | |
| Materials | XLB | VAW, IYM | GVZ on FRED for the gold leg |
| Real Estate | VNQ | XLRE, IYR | VNQ is the liquid one; XLRE only from 2015-10 |
| Communication Services | XLC | VOX, IYZ | XLC from 2018-06; IYZ covers telecom before that |
| FX (no factor yet) | FXE, UUP | | EVZ was the VIX method on FXE and is discontinued (2025-03); CME 6E options carry the history |

Minimal set (21 names): the primary column plus IWM, QQQ, MTUM, USMV, VLUE.

FRED implied-vol series held alongside (free, daily, long history): VIXCLS, VXNCLS,
RVXCLS, VXVCLS (VIX3M, term structure), OVXCLS, GVZCLS. EVZCLS is discontinued on FRED
(last observation 2025-03-11) and is not loaded.

Measurement per ETF per day: the two expiries bracketing 30 days, ATM call and put on each,
interpolated to a 30-day ATM implied vol; multiple ETFs per sector averaged with volume
weights.
