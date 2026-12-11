"""
BDE daily runner (v6.1)
=======================
Refreshes all data, updates the signal history, evaluates today, and logs the
result. On macOS it shows a notification when the action changes (e.g. WAIT ->
BUY) or when the Opportunity / Confirmation level changes.

Usage:
    python3 run_daily.py            # normal run
    python3 run_daily.py --notify-always   # notify even if nothing changed

Outputs (in reports/):
    daily_log.csv        one row per run day
    daily_status.json    latest full reading (for the dashboard or a quick look)

Schedule it with launchd: see scheduling/com.bde.daily.plist and the README.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from config import ENGINE_VERSION                      # noqa: E402
from utils.data_loader import load_btc, load_spx, load_dxy   # noqa: E402
from utils.fear_greed import load_fear_greed           # noqa: E402
from utils.funding_rate import load_funding_rate       # noqa: E402
from utils.puell_multiple import load_miners_revenue   # noqa: E402
from utils.relative_strength import load_eth           # noqa: E402
from engines.signal_history import _fit_engines, load_signal_history  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
LOG_CSV = os.path.join(REPORTS, "daily_log.csv")
STATUS_JSON = os.path.join(REPORTS, "daily_status.json")


def _notify(title: str, message: str) -> None:
    """macOS notification; silently ignored elsewhere."""
    if sys.platform != "darwin":
        return
    msg = message.replace('"', "'")
    ttl = title.replace('"', "'")
    try:
        subprocess.run(
            ["osascript", "-e", f'display notification "{msg}" with title "{ttl}" sound name "Glass"'],
            check=False, timeout=10,
        )
    except Exception:
        pass


def _refresh_all() -> list[str]:
    problems = []
    for name, fn in [("BTC", load_btc), ("SPX", load_spx), ("DXY", load_dxy),
                     ("Fear&Greed", load_fear_greed), ("Funding", load_funding_rate),
                     ("Miners revenue", load_miners_revenue), ("ETH", load_eth)]:
        try:
            fn(refresh=True)
        except Exception as exc:
            problems.append(f"{name}: {exc!r}"[:160])
    return problems


def main() -> int:
    notify_always = "--notify-always" in sys.argv
    os.makedirs(REPORTS, exist_ok=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problems = _refresh_all()
        btc, spx, dxy = load_btc(), load_spx(), load_dxy()
        history = load_signal_history(btc, spx, dxy)
        opp, conf, frag, env, euph, dec, cyc = _fit_engines(btc, spx, dxy)

        d = btc.index[-1]
        o, c, f, e, eu, cy = (x.evaluate(d) for x in (opp, conf, frag, env, euph, cyc))
        pos = history["current_position"]
        r = dec.decide(o, c, f, e, eu, cy, position=pos["state"], entry_date=pos.get("entry_date"))
    skipped = [str(w.message) for w in caught if "skipped in signal replay" in str(w.message)]

    stale_days = (pd.Timestamp.today().normalize() - d.normalize()).days
    row = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "engine_version": ENGINE_VERSION,
        "date": str(d.date()),
        "close": round(o.close, 2),
        "action": r.action,
        "position": pos["state"],
        "opportunity": o.opportunity_level,
        "opp_votes": f"{o.votes_yes}/{o.votes_available}",
        "confirmation": c.state,
        "fragility": f.state,
        "environment": e.regime,
        "euphoria": eu.state if eu else None,
        "phase": cy.phase,
        "days_since_top": cy.days_since_top,
        "power_law_z": round(o.power_law_z, 3),
        "puell": round(o.puell_value, 3) if o.puell_value is not None else None,
        "rp_depth": round(o.realized_depth_pct, 3),
        "fng": o.fng_value,
        "rsi_daily": round(c.rsi_daily, 1),
        "reason": " | ".join(r.suppressors)[:300],
    }

    prev = None
    if os.path.exists(LOG_CSV):
        try:
            log = pd.read_csv(LOG_CSV)
            if len(log):
                prev = log.iloc[-1].to_dict()
        except Exception:
            log = None
    new = pd.DataFrame([row])
    if os.path.exists(LOG_CSV):
        new.to_csv(LOG_CSV, mode="a", header=False, index=False)
    else:
        new.to_csv(LOG_CSV, index=False)

    status = dict(row)
    status.update({
        "signals": history["signals"][-6:],
        "data_problems": problems,
        "skipped_days": skipped,
        "data_age_days": stale_days,
        "context_votes": o.context_votes,
    })
    with open(STATUS_JSON, "w") as fh:
        json.dump(status, fh, indent=2, default=str)

    changed = prev is None or any(
        str(prev.get(k)) != str(row[k]) for k in ("action", "opportunity", "confirmation", "position"))
    # v6.2: a signal on the evaluated day is read from the history (the replay
    # has already moved the position, so today's action reads WAIT).
    todays = [s for s in history["signals"] if s["date"] == row["date"]]
    if todays:
        s0 = todays[-1]
        _notify(f"BDE: {s0['type']}", f"{row['date']} ${o.close:,.0f} · Opp {o.opportunity_level} · Conf {c.state}")
    elif changed or notify_always:
        _notify("BDE status changed" if changed else "BDE daily",
                f"{row['action']} · Opp {o.opportunity_level} ({row['opp_votes']}) · Conf {c.state} · ${o.close:,.0f}")
    if problems or skipped or stale_days > 2:
        _notify("BDE data warning",
                f"{len(problems)} source errors, {len(skipped)} skipped days, data {stale_days}d old")

    print(json.dumps(status, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
