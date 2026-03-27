# Trading Automation TODO

## Goal
Fully automated rebalance pipeline on a dedicated Debian box.

## Architecture

```
Debian box
├── miniconda (factor_model_geometry env)
├── IB Gateway + IBC (auto-login, session management)
├── cron (biweekly Friday ~3:30 PM ET):
│   1. Refresh data (yfinance + FRED)
│   2. Run backtest → new weights
│   3. Execute rebalance via Client Portal or socket API
└── monitoring / alerting
```

## Components

### 1. IB Gateway + IBC
- IB Gateway: headless IBKR API server (no GUI needed)
- IBC (IB Controller): open-source tool that automates Gateway login and restarts
  - Repo: https://github.com/IbcAlpha/IBC
  - Handles: daily auto-restart (IBKR kills sessions ~midnight ET), login, 2FA bypass
  - Config: `config.ini` with credentials + settings
- Ports: 4001 (live), 4002 (paper)

### 2. Authentication & Security
- **IBC stores credentials** in `config.ini` (plaintext username/password)
- **2FA options**:
  - IBKR mobile app push notification (requires manual approval — not fully headless)
  - IBKR Security Device (physical token) — not practical for automation
  - IBKR allows disabling 2FA for paper accounts
  - For live: request "trusted IP" exemption from IBKR (available for certain account types)
- **Security considerations for live trading**:
  - Encrypt credentials at rest (e.g., LUKS volume, or use a secrets manager)
  - Restrict network access to the box (firewall, SSH keys only)
  - Run IBC/Gateway as a dedicated non-root user
  - Set IBKR account-level protections: IP whitelist, max order size, daily loss limit
  - Consider IBKR's "read-only API" mode for monitoring vs "full trading" mode
  - The box itself becomes a critical security boundary — physical or VPS access = account access

### 3. Cron / Scheduler
- Biweekly (matching rebalance_freq: 2), Friday after market close
- Steps:
  1. `python -m pipeline.data` — refresh prices + macro
  2. `python run_experiment.py specs/champion.yaml --force-backtest`
  3. `python trading/rebalance.py --execute --strategy GE_1.25`
- Error handling: retry once, then alert (email/Slack/PagerDuty)
- Log all output to timestamped files

### 4. Monitoring
- Healthcheck: is IB Gateway connected? (ping auth/status endpoint)
- Post-rebalance: verify positions match target weights
- Daily P&L tracking (optional)
- Alert channels: email, Slack webhook, or simple SMS via Twilio

## Open Questions
- Paper vs live: start with paper, validate for N months before live
- VPS provider: Hetzner, DigitalOcean, or home server?
- Do we want a web dashboard for monitoring?
- Should the pipeline pull data from IBKR instead of yfinance? (see reference_ibkr_api.md)
- Backup rebalance mechanism if automation fails (manual fallback via IBKR Desktop)
