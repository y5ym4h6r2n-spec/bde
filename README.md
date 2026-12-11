# ₿ BDE v6.2 — Bitcoin Decision Engine

A signal-driven Bitcoin position system. Combines on-chain, macro, and cycle data into a single daily BUY / SELL / WAIT decision.

## Live Dashboard

👉 **[bde-v5.streamlit.app](https://bde-v5.streamlit.app)** *(update link after deploy)*

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py      # dashboard
python3 run_daily.py            # refresh data, log today's reading, notify on change
```

## Automatic monitor (GitHub Actions)

`monitor.py` runs on GitHub's servers via `.github/workflows/bde-monitor.yml` (kept locally in `github_workflow/`; the push script installs it),
whether or not your Mac is on:

- **Daily, 00:20 UTC:** full BDE on the new daily close. Alerts on BUY / SELL /
  emergency alert, or any change in action, Opportunity, Confirmation,
  Fragility or position.
- **Every 2 hours + 23:35 UTC:** live price treated as a provisional close.
  Alerts if a signal would fire at tonight's close, if price crosses the close
  that turns daily RSI back above 30, on a +/-7% move, or on a new cycle low.
  Each alert at most once per UTC day.

Alerts arrive as issues in this repo (GitHub emails you and notifies the GitHub
app). For instant phone pushes, add a repository secret `NTFY_TOPIC` (a long
random name) and subscribe to it in the free ntfy app. Latest reading:
`monitor/status.md`; history: `monitor/daily_log.csv`. Run it by hand from the
Actions tab ("BDE monitor" > Run workflow).

## Price floor website (GitHub Pages)

`floor_model.py` computes the realized-price floor (live floor = realized price
× the price/realized-price ratio at the previous bear's bottom; planning floor =
live floor − 10%) and its walk-forward validation, writing `site/data/`. The
monitor runs it after every daily close and the workflow publishes `site/` to
GitHub Pages: **https://y5ym4h6r2n-spec.github.io/bde/** (live price from
Coinbase, floors, current-bear chart, daily floor log, BDE reading).

Floor alerts: the daily close changing band (above / within 10% of the live
floor / below the live floor / below the planning floor), and the 2-hourly live
price entering any band but "above" (once per day each).

One-time setup: Settings > Pages > Source: **GitHub Actions**, then Actions >
BDE monitor > Run workflow > mode **site**.

The bear-market windows in `floor_model.py` are fixed; update them when this
bear ends and a new cycle top forms.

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

## v6.2 changes

See `reports/BDE_v6.2_changes.md` (local). Summary: a STRONG BUY deploys 50%
and the remaining 50% is now signalled as **ADD** (Opportunity EXCEPTIONAL, a
close within 10% of the live price floor, or Confirmation CONFIRMED); before
v6.2 nothing deployed it. The absolute Power Law vote is context only (every
historical signal unchanged). The monitor announces new BUY / ADD / SELL
signals from the signal history, so a BUY can no longer arrive as a
"status change". Schedule minutes moved (00:22, xx:07) so GitHub registers the
schedule afresh.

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
| Opportunity | Valuation — 6 votes: Power Law Z vs cycle low, realized price (time or depth below), 200WMA, Puell (absolute + vs cycle low), Fear & Greed. Absolute Power Law Z, funding and dominance shown as context. |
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
