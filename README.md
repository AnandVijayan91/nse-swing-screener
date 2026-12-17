# NSE Swing Trading Screener & Groww Portfolio Tracker

A simple Python + Streamlit swing-trading decision helper for common users: Today, Find Stocks, Check a Stock, My Trades, and More. It is also a screener built specifically for **Indian NSE stocks (Nifty 50, Nifty 100, Nifty 500, all regular EQ-series mainboard equity, and custom symbols)** powered by Yahoo Finance (`yfinance`), with a **Personal Interest & Style Inspector**, **SQLite Watchlist/Trade Journal**, and **Groww Account Sync**.

## Price-data accuracy

- Historical daily bars come from Yahoo Finance, but every equity's latest published end-of-day bar is aligned to the **official NSE bhavcopy** (`sec_bhavdata_full_DDMMYYYY.csv`) for Open, High, Low, Close, and Volume.
- Yahoo's adjusted history is scaled to the official close so split/dividend-adjusted returns are preserved while the displayed latest close matches NSE.
- If Yahoo publishes volume before Close, the incomplete bar is repaired instead of silently showing the previous day.
- Check a Stock shows the price date and source. Today shows how many scanned stocks are aligned to NSE bhavcopy and how many are on the latest date.
- During market hours, before that day's bhavcopy is published, prices remain Yahoo-delayed and should be verified in the broker before placing an order.

## Features

1. **Personal Fit & Strategy Advisor**
   - Inspects your risk tolerance, preferred holding period, win-rate vs. reward-to-risk style, capital/volatility limits, **and your existing tracked/Groww stocks** to recommend which swing strategy fits you best:
     - **Trend Pullback**, **Momentum Breakout**, or **Oversold Mean Reversion**
   - Ranks every screened NSE stock by **Overall Rank Score** with sector diversification, weekly trend alignment, upcoming earnings/ex-dividend alerts, and 6-month overhead resistance checks.

2. **Net-of-Charges Trade Plans & Exact-Pick Portfolio Backtester**
   - Automatically calculates Entry Zone, GTT Stop Loss, Target 1/2, Share Qty, **Groww Equity Delivery Charges (Brokerage, STT, Stamp Duty, DP, GST)**, Breakeven Price, and **Net Profit** with one-click copyable trade cards.
   - More includes a 5-year Nifty 100 exact-pick portfolio backtest: same live pick logic after each close, next-day entry only inside the entry zone, cash/position/sector/total-risk limits, gap-through-stop exits, slippage, Groww charges, and estimated tax. Strategy v3 keeps the v2 regime/trend/relative-strength gates, raises score/volume/liquidity thresholds (turnover at least ₹25 crore), requires a causal confirmation candle (strong bullish close above the previous day high or bullish engulfing) for Trend Pullback/Mean Reversion and a strong close for breakouts, keeps only the top 2 live ENTER NOW ideas, limits the backtest to 3 positions, 1 new position per day and 4.5% total risk, applies loss cooldowns, and keeps the 2R partial-profit/breakeven/20-EMA-trailing exit after 1.5R-partial and 7-day no-progress variants tested worse on identical entries. Point-in-time fundamentals/events are excluded to avoid look-ahead bias.
   - The older simplified strategy-rule backtest is labelled separately and is not presented as exact app-pick performance.

3. **Interactive Chart, Paper Trading & Performance Journal**
   - Multi-pane Plotly candlestick chart (`20 EMA`, `50 SMA`, `200 SMA`, Bollinger Bands, Volume, `RSI 14`) and ATR Position Sizer.
   - Local SQLite (`data/portfolio.db`) **Paper & Live Trade Journal** with realized Net P&L, R-multiples, cumulative equity curve, and optional **Groww API / CSV sync**.

4. **Near 52W High Preset & Safer Position Sizing**
   - Optional **All NSE Equity** universe using NSE's mainboard equity list, restricted to regular EQ-series shares. This scan is slower and includes illiquid small-cap stocks.
   - Optional Chartink-style preset: within an adjustable distance (up to 25%) of the 250-day high, close above ₹20 and the 20 EMA, weekly RSI below 85, weekly higher high, previous-day volume above 70,000, and previous-week volume above 200,000.
   - Quantity is capped by both risk per trade and a configurable maximum allocation per stock (20% by default). Quantity can be 0 when even one share exceeds those limits.

5. **Phase 1 Decision Card**
   - In Chart & Trade Plan, load a selected stock's fundamental quality, growth, balance-sheet safety, and valuation scores.
   - Checks ROE/ROCE, margins, cash conversion, revenue/profit CAGR, debt, interest coverage, PE/PEG, EV/EBITDA, and price/book.
   - Combines fundamentals with technical score, liquidity, earnings-event risk, and market regime into **BUY CANDIDATE / WATCH / WAIT / AVOID**, with hard vetoes and data-confidence shown.
   - Fundamentals are fetched per selected stock from Yahoo Finance and cached for seven days; missing data lowers confidence rather than being guessed.

6. **Phase 2 Portfolio Risk**
   - Today page shows money invested, cash available, total planned loss versus a safe limit, biggest sector exposure, and a Safe / Be careful / Too risky status.
   - Uses open live trades from My Trades plus synced Groww holdings without double-counting the same symbol.
   - Check a Stock adds a portfolio-fit decision: Fits your portfolio / Buy fewer shares / Skip for now, adjusting quantity for cash, existing stock/sector exposure, total open risk, and high correlation with existing holdings.

7. **Phase 3 Events & News**
   - Check a Stock automatically shows next results date, ex-dividend date, recent dividend/split actions, latest headlines with a simple tone label, and a plain event-risk status.
   - Results within seven days change the decision to Wait.
   - Today page can check upcoming events for live holdings and the top three ideas.
   - Event/news data is cached for 12 hours; headline tone is only a keyword check and important news should be read before deciding.

8. **Phase 4 Trade Manager, Holding-Period Plan & Benchmark**
   - Settings include preferred holding period, maximum holding period (1 month to 1 year), extension permission, annual return target, inflation/FD benchmarks, and estimated tax rate.
   - Check a Stock estimates a realistic holding range for Target 1 and Target 2 using target distance, ATR, setup, trend, relative strength, and market regime. It shows profile fit, review checkpoints, time stop, annualised return estimate, and the action plan if the target is not achieved.
   - Today and My Trades classify open trades as on track, slow but valid, not working, thesis broken, or target reached, with one action: Hold, Book partial profit, Move stop loss, Reduce, Exit, or Review urgently.
   - Benchmark dashboard compares realised plus open net profit after estimated charges/tax with inflation, FD, and the user's annual target. Holding-period estimates are ranges, not promised dates.

9. **Automated Daily Alerts (`notify.py`)**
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


Copy `.env.example` to `.env` if you want your Groww credentials prefilled in the app:

```env
GROWW_ACCESS_TOKEN=
GROWW_API_KEY=
GROWW_API_SECRET=
```

*(Note: Groww Trading API access tokens expire daily at 6:00 AM IST.)*

## Reliability testing

Strategy changes should be checked with walk-forward yearly periods, slippage/entry-delay/risk/position stress tests, and Monte Carlo trade-sequence simulation (`src/reliability.py`) before being treated as reliable. Historical results still need forward paper-trading validation.


## Research v4 preview (does not change Strategy v3)

Today shows a collapsed Research/v4 preview panel: market breadth (% above
50/200-day averages, % positive over 20 days) and leading sectors by
relative-strength percentile. Stock RS percentile (65% 60-day + 35% 20-day
RS versus Nifty) and sector RS percentile are causal annotations only.
Backtest research gates (breadth, sector percentile, RS percentile,
equity-curve drawdown throttle) default off, so frozen Strategy v3
ENTER NOW and paper-trading behaviour are unchanged. Exchange
announcements/results/ASM/bulk-deal/delivery-% and point-in-time
fundamentals are not integrated as historical gates because reliable
causal history is not available from current feeds; verify them manually
before any real order.

## Research v5 Early Watch (does not change Strategy v3/v4)

Today shows a collapsed Research/v5 Early Watch panel labelling stocks
Building base, Near breakout, or Extended — do not chase, from causal
features only: distance from 52-week/prior highs, 10/20-day base range,
contraction, volume dry-up, higher lows, rising relative strength, and
extension above the 20 EMA / RSI. It is a watch stage, not an entry
signal. Exact-pick backtest modes (pre-breakout base, extension cap,
breakout-retest, staged half-risk anticipation) default off in
`PortfolioBacktestConfig.research_v5_mode`; frozen v3/v4 paper tests
and live ENTER NOW are unchanged. In 2022-12-19–2026-12-15 exact-pick research none of the four v5 entry variants beat v4 breadth+RS (+18.68%); best was breakout-retest (+7.56%), so no v5 paper test was started.
