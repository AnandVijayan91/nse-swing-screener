# NSE Swing Trading Screener & Groww Portfolio Tracker

An interactive Python + Streamlit swing trading screener built specifically for **Indian NSE stocks (Nifty 50, Nifty 100, Nifty 500, all regular EQ-series mainboard equity, and custom symbols)** powered by Yahoo Finance (`yfinance`), with a **Personal Interest & Style Inspector**, **SQLite Watchlist/Trade Journal**, and **Groww Account Sync**.

## Features

1. **Personal Fit & Strategy Advisor**
   - Inspects your risk tolerance, preferred holding period, win-rate vs. reward-to-risk style, capital/volatility limits, **and your existing tracked/Groww stocks** to recommend which swing strategy fits you best:
     - **Trend Pullback**, **Momentum Breakout**, or **Oversold Mean Reversion**
   - Ranks every screened NSE stock by **Overall Rank Score** with sector diversification, weekly trend alignment, upcoming earnings/ex-dividend alerts, and 6-month overhead resistance checks.

2. **Net-of-Charges Trade Plans & 1-Year Walk-Forward Backtester**
   - Automatically calculates Entry Zone, GTT Stop Loss, Target 1/2, Share Qty, **Groww Equity Delivery Charges (Brokerage, STT, Stamp Duty, DP, GST)**, Breakeven Price, and **Net Profit** with one-click copyable trade cards.
   - Simulates 1-year historical performance with 50% partial exit at 2R, breakeven + 20 EMA trailing stop, and 0.35% round-trip slippage/tax drag.

3. **Interactive Chart, Paper Trading & Performance Journal**
   - Multi-pane Plotly candlestick chart (`20 EMA`, `50 SMA`, `200 SMA`, Bollinger Bands, Volume, `RSI 14`) and ATR Position Sizer.
   - Local SQLite (`data/portfolio.db`) **Paper & Live Trade Journal** with realized Net P&L, R-multiples, cumulative equity curve, and optional **Groww API / CSV sync**.

4. **Near 52W High Preset & Safer Position Sizing**
   - Optional **All NSE Equity** universe using NSE's mainboard equity list, restricted to regular EQ-series shares. This scan is slower and includes illiquid small-cap stocks.
   - Optional Chartink-style preset: within an adjustable distance (up to 25%) of the 250-day high, close above ₹20 and the 20 EMA, weekly RSI below 85, weekly higher high, previous-day volume above 70,000, and previous-week volume above 200,000.
   - Quantity is capped by both risk per trade and a configurable maximum allocation per stock (20% by default). Quantity can be 0 when even one share exceeds those limits.

5. **Automated Daily Alerts (`notify.py`)**
   - Run `python notify.py` (or schedule via Windows Task Scheduler at 3:45 PM IST) to save `data/latest_digest.txt` and dispatch urgent SL/Target alerts + Top 3 setups via Windows Toast, Telegram, or Email SMTP.

## Quick Start

```powershell
# 1. Activate virtual environment
.venv\Scripts\Activate.ps1

# 2. Launch interactive dashboard
streamlit run app.py

# Or run a quick terminal scan
python cli.py --universe "Nifty 50" --top 15
```

## Optional: Groww API Setup

Forgot password works without email using single-use recovery codes generated at signup or from Account Security in the sidebar. Set `ADMIN_USERNAME` in `.env` to your app username to enable the in-app admin password-reset panel; a locked-out admin on a host without shell access can temporarily set a long random `ADMIN_RESET_TOKEN` in deployment secrets and use Forgot Password → Admin locked out, then remove/rotate that token; server admins can also run `python cli.py --admin-reset-password USERNAME`. Optional forgot-password emails use `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, and `SMTP_PASS` in `.env`. Set `APP_BASE_URL` to the deployed app URL to include a reset link; otherwise the email contains a token to paste into the Forgot Password tab. New users add a recovery email at signup, and existing users can add one from the sidebar.

Copy `.env.example` to `.env` if you want your Groww credentials prefilled in the app:

```env
GROWW_ACCESS_TOKEN=
GROWW_API_KEY=
GROWW_API_SECRET=
```

*(Note: Groww Trading API access tokens expire daily at 6:00 AM IST.)*
