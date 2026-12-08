# ₿ BDE v6.1 — Bitcoin Decision Engine

A signal-driven Bitcoin position system. Combines on-chain, macro, and cycle data into a single daily BUY / SELL / WAIT decision.

## Live Dashboard

👉 **[bde-v5.streamlit.app](https://bde-v5.streamlit.app)** *(update link after deploy)*

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py      # dashboard
python3 run_daily.py            # refresh data, log today's reading, notify on change
```

## Daily run (macOS)

`run_daily.py` refreshes every data source, updates the signal history, and
writes `reports/daily_status.json` and `reports/daily_log.csv`. It shows a
macOS notification on BUY / SELL / alert, whenever the action, Opportunity or
Confirmation level changes, and when data is stale or a source fails.

Schedule it at 08:15 daily (one time, in Terminal):

```bash
cp scheduling/com.bde.daily.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.bde.daily.plist
launchctl start com.bde.daily      # run once now to test
```

Keep the project folder downloaded locally if it lives in iCloud Drive.

## v6.1 changes

See `reports/BDE_v6.1_changes.md`. Summary: Opportunity is scored from the 7
valuation votes (funding and BTC-dominance are context only); the realized-price
vote also fires on depth (>= 20% below RP); sell Condition A only fires for a
top dated after the entry; the signal cache is versioned; skipped days are
logged; funding refreshes merge instead of overwriting history.

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Set **Main file path** to `dashboard.py`.
4. Under **Advanced settings → Secrets**, add:

```toml
NASDAQ_API_KEY = "your_key_here"
```

5. Click **Deploy**.

## Engines

| Engine | Purpose |
|---|---|
| Opportunity | Valuation — 7 votes: Power Law Z (absolute + vs cycle low), realized price (time or depth below), 200WMA, Puell (absolute + vs cycle low), Fear & Greed. Funding and dominance shown as context. |
| Confirmation | Recovery structure — RSI crossovers, price vs SMAs |
| Cycle | Halving-based phase: BEAR → ACCUMULATION → BULL → DISTRIBUTION |
| Fragility | Macro stress — BTC crash, SPX drawdown, DMA slope |
| Environment | Liquidity regime — SPX golden cross, DXY trend, vol |
| Euphoria | Sell-side overvaluation — Pi Cycle, weekly RSI, Power Law Z |

## Data Sources

- **BTC**: Binance public REST API (no key needed)
- **SPX / DXY**: FRED public CSV
- **Fear & Greed**: Alternative.me API
- **On-chain (CVDD)**: NASDAQ Data Link (free key required)
