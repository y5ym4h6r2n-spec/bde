"""
BDE Monitor (v6.1)
==================
Automatic monitoring that runs without anyone opening the dashboard. Designed
for GitHub Actions (see .github/workflows/bde-monitor.yml) but also runs on a
Mac or any machine with Python.

Two modes
---------
  python3 monitor.py daily      After the 00:00 UTC daily close. Refreshes all
                                data, runs the full BDE, logs the reading, and
                                alerts on a signal (BUY / SELL / BUY_ALERT) or
                                on any change in action, Opportunity,
                                Confirmation, Fragility or position.

  python3 monitor.py intraday   Every few hours. Treats the live BTC price as a
                                provisional daily close and re-runs the BDE, so
                                you hear BEFORE the close if a signal is about
                                to fire. Also alerts on:
                                  - a move of +/-7% vs the last daily close
                                  - a new cycle low (below the lowest close
                                    since the confirmed top)
                                  - price crossing the close that turns daily
                                    RSI back above 30 (the Confirmation trigger)
                                Each alert fires at most once per UTC day.

  python3 monitor.py site       Rebuild the price floor model and website data only.
  python3 monitor.py test       Send a test alert through every configured channel.

  Add --dry-run to print alerts without sending them.

Alert channels (all optional, used when configured)
--------------------------------------------------
  GitHub issue   when GITHUB_TOKEN and GITHUB_REPOSITORY are set (automatic in
                 GitHub Actions). GitHub notifies the repo owner by email and in
                 the GitHub app.
  ntfy push      when NTFY_TOPIC is set: instant phone push via the free ntfy
                 app (https://ntfy.sh), subscribe to the same topic name.
  macOS banner   when run on a Mac.

State and logs live in monitor/ (committed back to the repo by the workflow):
  monitor/state.json     last daily reading + alerts already sent per day
  monitor/daily_log.csv  one row per daily close
  monitor/status.md      latest reading, readable on GitHub
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from datetime import datetime, timezone

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from config import ENGINE_VERSION  # noqa: E402

MON_DIR = os.path.join(ROOT, "monitor")
STATE_FILE = os.path.join(MON_DIR, "state.json")
LOG_CSV = os.path.join(MON_DIR, "daily_log.csv")
STATUS_MD = os.path.join(MON_DIR, "status.md")

BIG_MOVE = 0.07          # intraday move vs last daily close that triggers an alert
RSI_TRIGGER = 30.0       # Confirmation's rsi_cross_30 level
DRY_RUN = "--dry-run" in sys.argv


# ── Alerts ────────────────────────────────────────────────────────────────────

def notify(title: str, body: str, urgent: bool = False) -> None:
    title = f"BDE: {title}"
    print(f"\n[ALERT{' URGENT' if urgent else ''}] {title}\n{body}\n")
    if DRY_RUN:
        return
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if token and repo:
        # Assign + @mention the repo owner: GitHub always notifies assignees and
        # mentioned users (email / app), whatever their watch setting is.
        owner = os.environ.get("BDE_NOTIFY_USER") or os.environ.get("GITHUB_REPOSITORY_OWNER") \
            or repo.split("/")[0]
        try:
            r = requests.post(
                f"https://api.github.com/repos/{repo}/issues",
                headers={"Authorization": f"Bearer {token}",
                         "Accept": "application/vnd.github+json"},
                json={"title": title, "assignees": [owner],
                      "body": f"@{owner}\n\n" + body + "\n\n_Sent by BDE monitor (GitHub Actions)._"},
                timeout=20,
            )
            if r.status_code >= 300:
                print(f"  GitHub issue failed: {r.status_code} {r.text[:200]}")
        except Exception as exc:
            print(f"  GitHub issue failed: {exc!r}")
    topic = os.environ.get("NTFY_TOPIC")
    if topic:
        try:
            requests.post(
                f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=20,
                headers={"Title": title.encode("ascii", "ignore").decode(),
                         "Priority": "urgent" if urgent else "default",
                         "Tags": "rotating_light" if urgent else "chart_with_upwards_trend"},
            )
        except Exception as exc:
            print(f"  ntfy failed: {exc!r}")
    if sys.platform == "darwin":
        msg = body.split("\n")[0].replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "{title}"'],
                       check=False, timeout=10)


# ── State ─────────────────────────────────────────────────────────────────────

def load_state() -> dict:
    try:
        with open(STATE_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {"last_daily": None, "alerts_sent": {}}


def save_state(state: dict) -> None:
    os.makedirs(MON_DIR, exist_ok=True)
    # keep 14 days of alert history
    days = sorted(state.get("alerts_sent", {}))[-14:]
    state["alerts_sent"] = {d: state["alerts_sent"][d] for d in days}
    with open(STATE_FILE, "w") as fh:
        json.dump(state, fh, indent=2, default=str)


def once_per_day(state: dict, key: str) -> bool:
    """True the first time `key` is seen today (UTC); records it."""
    today = str(datetime.now(timezone.utc).date())
    sent = state.setdefault("alerts_sent", {}).setdefault(today, [])
    if key in sent:
        return False
    sent.append(key)
    return True


# ── Engine helpers ────────────────────────────────────────────────────────────

def rsi_trigger_close(close: pd.Series, level: float = RSI_TRIGGER) -> float | None:
    """Close needed on the next candle for Wilder RSI(14) to end above `level`.
    None if RSI is already above it."""
    d = close.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    al = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rsi = 100 - 100 / (1 + ag / al) if al > 0 else 100.0
    if rsi > level:
        return None
    k = level / (100 - level)               # required avg_gain / avg_loss
    up_move = k * 13 * al - 13 * ag          # gain needed on the next close
    return float(close.iloc[-1] + max(up_move, 0.0))


def evaluate(btc, spx, dxy, history):
    from engines.signal_history import _fit_engines
    opp, conf, frag, env, euph, dec, cyc = _fit_engines(btc, spx, dxy)
    d = btc.index[-1]
    o, c, f, e, eu, cy = (x.evaluate(d) for x in (opp, conf, frag, env, euph, cyc))
    pos = history["current_position"]
    r = dec.decide(o, c, f, e, eu, cy, position=pos["state"], entry_date=pos.get("entry_date"))
    return d, o, c, f, e, eu, cy, r, pos


def reading(d, o, c, f, e, eu, cy, r, pos) -> dict:
    return {
        "date": str(d.date()),
        "close": round(float(o.close), 2),
        "action": r.action,
        "position": pos["state"],
        "opportunity": o.opportunity_level,
        "opp_votes": f"{o.votes_yes}/{o.votes_available}",
        "confirmation": c.state,
        "fragility": f.state,
        "environment": e.regime,
        "phase": cy.phase,
        "days_since_top": cy.days_since_top,
        "power_law_z": round(float(o.power_law_z), 3),
        "puell": round(float(o.puell_value), 3) if o.puell_value is not None else None,
        "rp_depth": round(float(o.realized_depth_pct), 3),
        "fng": o.fng_value,
        "rsi_daily": round(float(c.rsi_daily), 1),
        "reason": " | ".join(r.suppressors)[:300],
        "size": pos.get("size") if pos.get("state") == "LONG" else None,
    }


def fmt(row: dict) -> str:
    size = row.get("size")
    held = f", {size:.0%} invested" if size and size < 1 else ""
    return (f"{row['date']} close ${row['close']:,.0f}\n"
            f"Action {row['action']} (position {row['position']}{held})\n"
            f"Opportunity {row['opportunity']} {row['opp_votes']} · Confirmation {row['confirmation']} "
            f"· Fragility {row['fragility']} · {row['phase']} day {row['days_since_top']}\n"
            f"PL Z {row['power_law_z']} · Puell {row['puell']} · RP depth {row['rp_depth']:.0%} "
            f"· F&G {row['fng']} · RSI {row['rsi_daily']}")


def cycle_low_close(btc: pd.DataFrame, top_date) -> tuple[float, str] | None:
    if top_date is None:
        return None
    s = btc["Close"].loc[pd.Timestamp(top_date):]
    return float(s.min()), str(s.idxmin().date())


def write_status(row: dict, extra: list[str]) -> None:
    os.makedirs(MON_DIR, exist_ok=True)
    lines = [f"# BDE status (engine v{ENGINE_VERSION})", "",
             f"_Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC_", "",
             "| | |", "|---|---|"]
    for k in ("date", "close", "action", "position", "opportunity", "opp_votes", "confirmation",
              "fragility", "environment", "phase", "days_since_top", "power_law_z", "puell",
              "rp_depth", "fng", "rsi_daily"):
        lines.append(f"| {k} | {row.get(k)} |")
    lines += ["", f"Reason: {row.get('reason')}", ""] + [f"- {x}" for x in extra]
    with open(STATUS_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ── Signals ───────────────────────────────────────────────────────────────────

def signal_key(s: dict) -> str:
    return f"{s['type']}:{s['date']}"


def announce_new_signals(state: dict, signals: list[dict], body: str, as_of: str) -> list[dict]:
    """Urgent alert for each signal not announced before. On the first run with
    this logic, signals up to the last day the monitor already processed count
    as announced (its earlier alerts covered them); later ones are announced."""
    seen = state.get("signals_seen")
    keys = [signal_key(s) for s in signals]
    if seen is None:
        done = (state.get("last_daily") or {}).get("date")
        cutoff = done or str((pd.Timestamp(as_of) - pd.Timedelta(days=2)).date())
        seen = [signal_key(s) for s in signals if s["date"] <= cutoff]
    new = [s for s in signals if signal_key(s) not in seen]
    for s in new:
        price = f"${s['price']:,.0f}"
        if s["type"] == "BUY":
            size = float(s.get("size", 1.0))
            title = f"BUY signal at the {s['date']} close ({price}): deploy {size:.0%} of the allocation"
            extra = ("STRONG entry: the remaining 50% waits for an ADD signal "
                     "(EXCEPTIONAL, a close within 10% of the live floor, or Confirmation CONFIRMED).") if size < 1 else ""
        elif s["type"] == "ADD":
            title = f"ADD signal at the {s['date']} close ({price}): deploy the remaining 50%"
            extra = "Why: " + "; ".join(s.get("reasons", []))
        elif s["type"] == "SELL":
            title = f"SELL signal at the {s['date']} close ({price})"
            extra = ""
        else:
            title = f"{s['type']} at the {s['date']} close ({price}) (informational)"
            extra = ""
        notify(title, (extra + "\n\n" if extra else "") + body, urgent=s["type"] != "BUY_ALERT")
    state["signals_seen"] = keys
    return new


# ── Price floor model (floor_model.py -> site/data) ─────────────────────────
SITE_DATA = os.path.join(ROOT, "site", "data")
FLOOR_STATUS = os.path.join(SITE_DATA, "status.json")
BAND_TEXT = {"above": "above the floor", "near": "within 10% of the live floor",
             "below_live": "BELOW the live floor", "model_failed": "BELOW the planning floor (model failed)"}


def floor_band(price: float, fs: dict) -> str:
    if price < fs["planning_floor"]:
        return "model_failed"
    if price < fs["live_floor"]:
        return "below_live"
    return "near" if price / fs["live_floor"] - 1 < fs.get("near_threshold", 0.10) else "above"


def load_floor_status() -> dict | None:
    try:
        with open(FLOOR_STATUS) as fh:
            return json.load(fh)
    except Exception:
        return None


def floor_text(fs: dict, price: float) -> str:
    return (f"Live floor ${fs['live_floor']:,.0f} · planning floor ${fs['planning_floor']:,.0f} "
            f"· price ${price:,.0f} is {price / fs['live_floor'] - 1:+.1%} vs the live floor "
            f"(floor data through {fs['date']})")


def run_floor_model(state: dict) -> dict | None:
    """Rebuild the floor model and site data; alert when the daily close changes floor band."""
    r = subprocess.run([sys.executable, os.path.join(ROOT, "floor_model.py"), "--fetch"],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        if once_per_day(state, "floor_model_failed"):
            notify("floor model update failed", "floor_model.py exited with an error; the site keeps "
                   "yesterday's floor.\n" + (r.stderr or r.stdout)[-800:])
        return None
    fs = load_floor_status()
    if not fs:
        return None
    band, prev = fs["band"], state.get("last_floor_band")
    if band != prev and prev is not None and once_per_day(state, f"floor_band_{band}"):
        urgent = band in ("below_live", "model_failed")
        notify(f"daily close {BAND_TEXT[band]} (was {BAND_TEXT.get(prev, prev)})",
               floor_text(fs, fs["price"]), urgent=urgent)
    state["last_floor_band"] = band
    return fs


# ── Modes ─────────────────────────────────────────────────────────────────────

def run_daily(state: dict) -> None:
    from utils.data_loader import load_btc, load_spx, load_dxy
    from utils.fear_greed import load_fear_greed
    from utils.funding_rate import load_funding_rate
    from utils.puell_multiple import load_miners_revenue
    from utils.relative_strength import load_eth
    from engines.signal_history import load_signal_history

    problems = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, fn in [("BTC", load_btc), ("SPX", load_spx), ("DXY", load_dxy),
                         ("Fear&Greed", load_fear_greed), ("Miners revenue", load_miners_revenue),
                         ("ETH", load_eth), ("Funding (context only)", load_funding_rate)]:
            try:
                fn(refresh=True)
            except Exception as exc:
                problems.append(f"{name}: {exc!r}"[:160])
        btc, spx, dxy = load_btc(), load_spx(), load_dxy()
        history = load_signal_history(btc, spx, dxy)
        res = evaluate(btc, spx, dxy, history)
    skipped = [str(w.message) for w in caught if "skipped in signal replay" in str(w.message)]

    row = reading(*res)
    prev = state.get("last_daily") or {}
    age = (pd.Timestamp(datetime.now(timezone.utc).date()) - pd.Timestamp(row["date"])).days

    trig = rsi_trigger_close(btc["Close"])
    extra = []
    if trig:
        extra.append(f"Daily RSI {row['rsi_daily']} < 30: Confirmation's RSI trigger needs a close "
                     f"above ${trig:,.0f} ({trig / row['close'] - 1:+.1%}).")
    lowinfo = cycle_low_close(btc, res[6].last_top_date)
    if lowinfo:
        extra.append(f"Lowest close since the top: ${lowinfo[0]:,.0f} on {lowinfo[1]}.")
    write_status(row, extra + [f"Data problems: {problems or 'none'}", f"Skipped days: {len(skipped)}"])

    log_row = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "engine_version": ENGINE_VERSION, **row}
    os.makedirs(MON_DIR, exist_ok=True)
    pd.DataFrame([log_row]).to_csv(LOG_CSV, mode="a", header=not os.path.exists(LOG_CSV), index=False)

    body = fmt(row) + ("\n" + "\n".join(extra) if extra else "") + f"\nReason: {row['reason']}"
    # v6.2: signals are read from the signal history, not from today's action.
    # A BUY recorded in the replay already shows the position as LONG, so the
    # day's action reads WAIT; detecting new history entries catches it.
    new_signals = announce_new_signals(state, history["signals"], body, row["date"])
    if not new_signals:
        changed = [k for k in ("action", "opportunity", "confirmation", "fragility", "position")
                   if prev and str(prev.get(k)) != str(row[k])]
        if changed and once_per_day(state, f"daily_change_{row['date']}"):
            what = ", ".join(f"{k} {prev.get(k)} -> {row[k]}" for k in changed)
            notify(f"status change ({what})", body)
        elif not prev and once_per_day(state, "daily_first_run"):
            notify("monitor is running", "First daily reading:\n" + body)
    if (problems or skipped or age > 2) and once_per_day(state, "data_warning"):
        notify("data warning", f"Source errors: {problems}\nSkipped days: {len(skipped)}\n"
                               f"Last candle {row['date']} ({age}d old)")
    state["last_daily"] = row
    os.makedirs(SITE_DATA, exist_ok=True)
    with open(os.path.join(SITE_DATA, "bde.json"), "w") as fh:
        json.dump(row, fh, indent=1)
    run_floor_model(state)


def run_intraday(state: dict) -> None:
    from utils.data_loader import load_btc, load_spx, load_dxy
    from engines.signal_history import load_signal_history

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        btc, spx, dxy = load_btc(), load_spx(), load_dxy()     # refreshes if > 1 day old
        history = load_signal_history(btc, spx, dxy)

    r = requests.get("https://api.exchange.coinbase.com/products/BTC-USD/ticker", timeout=20,
                     headers={"User-Agent": "BDE-monitor/1.0"})
    r.raise_for_status()
    live = float(r.json()["price"])
    now = datetime.now(timezone.utc)
    today = pd.Timestamp(now.date())
    last_close = float(btc["Close"].iloc[-1])
    last_date = str(btc.index[-1].date())
    move = live / last_close - 1
    print(f"Live BTC ${live:,.0f} ({move:+.1%} vs {last_date} close ${last_close:,.0f}) at {now:%H:%M} UTC")

    # Provisional candle: today's close = live price.
    prov = btc.copy()
    if today not in prov.index:
        row = {col: 0.0 for col in prov.columns}
        row.update({"Open": last_close, "High": max(live, last_close), "Low": min(live, last_close),
                    "Close": live})
        prov.loc[today] = [row.get(col, live) for col in prov.columns]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = evaluate(prov, spx, dxy, history)
    p = reading(*res)
    print("Provisional:", json.dumps(p))

    hrs_to_close = 24 - now.hour - now.minute / 60
    tag = f"(live ${live:,.0f}, {hrs_to_close:.0f}h to the 00:00 UTC close)"

    pos = res[8]
    if pos.get("state") == "LONG" and float(pos.get("size") or 1.0) < 1.0:
        from engines.staging import add_reasons
        fs0 = load_floor_status()
        reasons = add_reasons(res[1], res[2], live, fs0["live_floor"] if fs0 else None)
        if reasons and once_per_day(state, "prov_ADD"):
            notify(f"ADD likely at tonight's close {tag}",
                   "If BTC closes near the current price, BDE will signal ADD (deploy the remaining 50%) "
                   "at the 00:00 UTC close.\nWhy: " + "; ".join(reasons) + "\n" + fmt(p), urgent=True)

    if p["action"] in ("BUY", "SELL", "BUY_ALERT") and once_per_day(state, f"prov_{p['action']}"):
        notify(f"{p['action']} likely at tonight's close {tag}",
               "If BTC closes near the current price, BDE will signal "
               f"{p['action']} at the 00:00 UTC close.\n" + fmt(p) + f"\nReason: {p['reason']}",
               urgent=True)

    trig = rsi_trigger_close(btc["Close"])
    if trig and live > trig and once_per_day(state, "rsi_trigger"):
        notify(f"price above the RSI trigger ${trig:,.0f} {tag}",
               f"A daily close above ${trig:,.0f} turns daily RSI back above 30 "
               f"(Confirmation's trigger). Provisional reading:\n" + fmt(p))

    if abs(move) >= BIG_MOVE and once_per_day(state, f"move_{'up' if move > 0 else 'down'}"):
        notify(f"BTC {move:+.1%} since the last close {tag}",
               f"Last close {last_date} ${last_close:,.0f}; now ${live:,.0f}.\n"
               "Provisional reading:\n" + fmt(p))

    lowinfo = cycle_low_close(btc, res[6].last_top_date)
    if lowinfo and live < lowinfo[0] and once_per_day(state, "new_cycle_low"):
        notify(f"new cycle low {tag}",
               f"BTC ${live:,.0f} is below the lowest close since the top "
               f"(${lowinfo[0]:,.0f} on {lowinfo[1]}).\nProvisional reading:\n" + fmt(p))

    fs = load_floor_status()
    if fs:
        band = floor_band(live, fs)
        if band != "above" and once_per_day(state, f"floor_live_{band}"):
            notify(f"live price {BAND_TEXT[band]} {tag}", floor_text(fs, live) +
                   "\nThe daily close decides; this is the intraday price.", urgent=band != "near")

    state["last_intraday"] = {"at": now.isoformat(timespec="minutes"), "live": live,
                              "provisional_action": p["action"],
                              "opportunity": p["opportunity"], "confirmation": p["confirmation"]}


def main() -> int:
    mode = next((a for a in sys.argv[1:] if not a.startswith("--")), "daily")
    state = load_state()
    if mode == "daily":
        run_daily(state)
    elif mode == "intraday":
        run_intraday(state)
    elif mode == "site":
        run_floor_model(state)
    elif mode == "test":
        notify("test alert", "If you got this by email / GitHub app / ntfy, BDE alerts reach you.")
        return 0
    else:
        print(__doc__)
        return 2
    if not DRY_RUN:
        save_state(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
