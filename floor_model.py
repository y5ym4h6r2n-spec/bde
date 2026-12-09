"""
BDE price floor model (realized-price floor): daily build for the website + alerts.

Model
-----
  live_floor(t)     = realized_price(t) * k
  k                 = price / realized_price at the PREVIOUS bear market's bottom
  planning_floor(t) = live_floor(t) * 0.90   (buffer for forecasts made early in a bear)

Inputs (downloaded as JSON before running):
  market-price.json        blockchain.info /charts/market-price (daily USD)
  difficulty.json          blockchain.info /charts/difficulty
  realized_price.json      charts.bgeometrics.com/files/realized_price.json
  true_market_mean.json    charts.bgeometrics.com/files/true_market_mean.json
  lth_realized_price.json  charts.bgeometrics.com/files/lth_realized_price.json

Every model is fitted only on data available before each bear market's top
(walk-forward), then scored on that bear. Writes one JSON file per table.
"""
import json, os, sys
import numpy as np, pandas as pd, numpy.linalg as la

import tempfile
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "site", "data") + os.sep
BUFFER = 0.10
NEAR = 0.10          # "near the floor" when price is within 10% above the live floor
SOURCES = {
    "market-price": "https://api.blockchain.info/charts/market-price?timespan=all&format=json&sampled=false",
    "difficulty": "https://api.blockchain.info/charts/difficulty?timespan=all&format=json&sampled=false",
    "realized_price": "https://charts.bgeometrics.com/files/realized_price.json",
    "true_market_mean": "https://charts.bgeometrics.com/files/true_market_mean.json",
    "lth_realized_price": "https://charts.bgeometrics.com/files/lth_realized_price.json",
}


def fetch_inputs(dest: str) -> None:
    """Download every input to `dest` (a temp dir: inputs are not committed)."""
    for name, url in SOURCES.items():
        r = requests.get(url, timeout=60, headers={"User-Agent": "BDE-floor/1.0 (+https://github.com/y5ym4h6r2n-spec/bde)"})
        r.raise_for_status()
        if not r.text.lstrip().startswith(("[", "{")):
            raise RuntimeError(f"{name}: not JSON")
        with open(os.path.join(dest, name + ".json"), "w") as fh:
            fh.write(r.text)


if len(sys.argv) > 1 and sys.argv[1] != "--fetch":
    D = sys.argv[1].rstrip("/") + "/"
else:
    D = tempfile.mkdtemp(prefix="bde-floor-") + "/"
    fetch_inputs(D)
os.makedirs(OUT, exist_ok=True)

def bci(n):
    v = json.load(open(D + n + ".json"))["values"]
    s = pd.Series({pd.to_datetime(x["x"], unit="s").normalize(): x["y"] for x in v}).sort_index()
    return s[~s.index.duplicated()]
def bg(n):
    v = json.load(open(D + n + ".json"))
    s = pd.Series({pd.to_datetime(t, unit="ms").normalize(): y for t, y in v}).dropna().sort_index()
    return s[~s.index.duplicated()]

raw_price = bci("market-price")
END = raw_price.index[-1]
idx = pd.date_range("2010-08-18", END)
price = raw_price.reindex(idx).interpolate(limit=7)
diff = bci("difficulty").reindex(idx).ffill()
rp = bg("realized_price").reindex(idx).interpolate(limit=7).ffill(limit=7)
tmm = bg("true_market_mean").reindex(idx).interpolate(limit=7).ffill(limit=7)
lth = bg("lth_realized_price").reindex(idx).interpolate(limit=7).ffill(limit=7)
G = pd.Timestamp("2009-01-03")
logt = pd.Series(np.log((idx - G).days.values.astype(float)), idx)
lp = np.log(price)

# Bear windows: cycle top -> end of the search window for the bottom.
BEARS = {"2011": ("2011-06-08", "2012-01-31"), "2015": ("2013-12-04", "2015-08-31"),
         "2018": ("2017-12-17", "2019-03-31"), "2022": ("2021-11-10", "2023-01-31"),
         "2026": ("2025-10-06", str(END.date()))}
ORDER = list(BEARS)
TESTED = ["2015", "2018", "2022", "2026"]

def bottom(k):
    a, b = BEARS[k]; w = price.loc[a:b]; return w.idxmin(), float(w.min())
def ratio(metric, k):
    d, p = bottom(k); return p / float(metric[d])
def top_price(k):
    a = pd.Timestamp(BEARS[k][0]); return float(price.loc[a - pd.Timedelta(days=30): a + pd.Timedelta(days=30)].max())

def qreg(X, y, q=0.02, it=300):
    beta = la.lstsq(X, y, rcond=None)[0]
    for _ in range(it):
        r = y - X @ beta; w = np.where(r >= 0, q, 1 - q) / np.maximum(np.abs(r), 1e-6); W = np.sqrt(w)
        beta = la.lstsq(X * W[:, None], y * W, rcond=None)[0]
    return beta

def floors_for(k):
    """Floor series for bear k, built only from information before its top."""
    top = pd.Timestamp(BEARS[k][0]); hist = lp.loc[:top].dropna(); out = {}
    x = logt[hist.index].values
    b = qreg(np.c_[np.ones_like(x), x], hist.values)
    out["Power law floor"] = np.exp(b[0] + b[1] * logt)
    b2 = qreg(np.c_[np.ones_like(x), x, x ** 2], hist.values)
    out["Curved power law"] = np.exp(b2[0] + b2[1] * logt + b2[2] * logt ** 2)
    ld = np.log(diff[hist.index]).values; m = np.isfinite(ld)
    b3 = qreg(np.c_[np.ones(m.sum()), ld[m]], hist.values[m])
    out["Mining-difficulty floor"] = np.exp(b3[0] + b3[1] * np.log(diff))
    prev = ORDER[ORDER.index(k) - 1]
    for name, s in [("Realized price (this model)", rp), ("True market mean", tmm), ("LTH realized price", lth)]:
        r = ratio(s, prev)
        if np.isfinite(r): out[name] = s * r
    return out

def pct(x): return None if x is None or not np.isfinite(x) else round(float(x), 4)

def write(name, rows, columns, extra_meta=()):
    meta = [{"label": "Code", "value": "floor_model.py in github.com/y5ym4h6r2n-spec/bde"},
            {"label": "Inputs", "value": "blockchain.info market-price and difficulty; charts.bgeometrics.com realized_price, true_market_mean, lth_realized_price"},
            {"label": "Data through", "value": str(END.date())}] + list(extra_meta)
    with open(OUT + name + ".json", "w") as fh:
        json.dump({"rows": rows, "columns": columns, "meta": meta}, fh, separators=(",", ":"))

# ── Multiplier per bear (walk-forward) ───────────────────────────────────────
K = {k: ratio(rp, ORDER[ORDER.index(k) - 1]) for k in TESTED}

# ── 1. History: weekly price vs live floor ───────────────────────────────────
hist_rows = []
kt = pd.Series(np.nan, idx)
for k in TESTED:
    kt.loc[BEARS[k][0]:] = K[k]
weekly = pd.date_range("2013-12-04", END, freq="7D").union([END])
for d in weekly:
    if not np.isfinite(price[d]) or not np.isfinite(rp[d]): continue
    f = rp[d] * kt[d]
    hist_rows.append({"date": str(d.date()), "price": round(float(price[d]), 2),
                      "realized_price": round(float(rp[d]), 2), "k": round(float(kt[d]), 3),
                      "live_floor": round(float(f), 2), "planning_floor": round(float(f * (1 - BUFFER)), 2)})
write("floor_history", hist_rows, ["date", "price", "realized_price", "k", "live_floor", "planning_floor"])

# ── 2. Bear-by-bear results ──────────────────────────────────────────────────
bear_rows = []
for k in ORDER:
    a = pd.Timestamp(BEARS[k][0]); d, p = bottom(k); tp = top_price(k)
    row = {"bear": k, "top_date": str(a.date()), "top_price": round(tp, 2),
           "bottom_date": str(d.date()), "bottom_price": round(p, 2), "drawdown": pct(p / tp - 1),
           "realized_price_at_bottom": round(float(rp[d]), 2), "bottom_ratio": round(p / float(rp[d]), 3),
           "months_top_to_bottom": round((d - a).days / 30.44, 1),
           "k_used": None, "floor_at_bottom": None, "bottom_vs_floor": None, "worst_day_vs_floor": None,
           "days_below_floor": None, "status": "provisional (bear not over)" if k == "2026" else "complete"}
    if k in TESTED:
        f = rp * K[k]; w = price.loc[BEARS[k][0]:BEARS[k][1]]; rr = w / f.loc[w.index]
        row.update({"k_used": round(K[k], 3), "floor_at_bottom": round(float(f[d]), 2),
                    "bottom_vs_floor": pct(p / float(f[d]) - 1), "worst_day_vs_floor": pct(float(rr.min()) - 1),
                    "days_below_floor": int((rr < 1).sum())})
    if k == "2011": row["status"] = "reference only (sets k for 2015)"
    bear_rows.append(row)
write("bears", bear_rows, list(bear_rows[0].keys()))

# ── 3. Accuracy vs other models, three forecast horizons ─────────────────────
acc = []
order_models = ["Realized price (this model)", "True market mean", "LTH realized price",
                "Power law floor", "Curved power law", "Mining-difficulty floor"]
for hz in ["Live floor (worst day of the bear)", "Forecast 180 days after the top", "Forecast at the top"]:
    res = {m: {} for m in order_models}
    for k in TESTED:
        d, p = bottom(k); a = pd.Timestamp(BEARS[k][0])
        for m, f in floors_for(k).items():
            fixed_curve = m in ("Power law floor", "Curved power law")
            if hz.startswith("Live"):
                w = price.loc[BEARS[k][0]:BEARS[k][1]]; e = float((w / f.loc[w.index]).min()) - 1
            elif fixed_curve:
                e = p / float(f[d]) - 1   # a fixed curve's value for the bottom date is known at the top
            else:
                # live metrics (cost basis, difficulty): only today's value is known when forecasting
                t = a + pd.Timedelta(days=180 if "180 days" in hz else 0); e = p / float(f[t]) - 1
            res[m][k] = e
    for m in order_models:
        errs = [res[m].get(k) for k in TESTED]
        valid = [e for e in errs if e is not None and np.isfinite(e)]
        acc.append({"horizon": hz, "model": m, **{f"e{k}": pct(res[m].get(k)) for k in TESTED},
                    "tests": len(valid), "broken": sum(e < 0 for e in valid),
                    "avg_abs_error": pct(np.mean([abs(e) for e in valid]))})
write("accuracy", acc, ["horizon", "model", "e2015", "e2018", "e2022", "e2026", "tests", "broken", "avg_abs_error"])

# ── 4. Development tests: multiplier rule, drift projection ──────────────────
R = {k: ratio(rp, k) for k in ORDER}
rules = {"Previous bear's ratio (chosen)": lambda pr: pr[-1],
         "Lowest of all prior ratios": lambda pr: min(pr),
         "Average of prior ratios": lambda pr: float(np.mean(pr)),
         "Trend: previous + last step": lambda pr: pr[-1] + (pr[-1] - pr[-2]) if len(pr) > 1 else None,
         "Previous + half the last step": lambda pr: pr[-1] + 0.5 * (pr[-1] - pr[-2]) if len(pr) > 1 else None}
dev = []
for name, fn in rules.items():
    row = {"test": "Multiplier rule", "variant": name}; errs = []
    for k in TESTED:
        m = fn([R[x] for x in ORDER[:ORDER.index(k)]])
        if m is None: row[f"e{k}"] = None; continue
        w = price.loc[BEARS[k][0]:BEARS[k][1]]; e = float((w / (rp.loc[w.index] * m)).min()) - 1
        row[f"e{k}"] = pct(e); errs.append(e)
    row.update({"broken": sum(e < 0 for e in errs), "avg_abs_error": pct(np.mean([abs(e) for e in errs]))})
    dev.append(row)
dur = {}; g = {}
for k in ORDER:
    a = pd.Timestamp(BEARS[k][0]); d, p = bottom(k); m = (d - a).days / 30.44
    dur[k] = m; g[k] = (float(rp[d]) / float(rp[a])) ** (1 / m) - 1
for name in ["Static floor, forecast 180 days after the top", "Static floor minus 10% buffer (planning floor, chosen)",
             "Drift-projected floor to expected bottom date"]:
    row = {"test": "Forecast method", "variant": name}; errs = []
    for k in TESTED:
        pri = ORDER[:ORDER.index(k)]; a = pd.Timestamp(BEARS[k][0]); t = a + pd.Timedelta(days=180); d, p = bottom(k)
        f = float(rp[t]) * K[k]
        if "buffer" in name: f *= (1 - BUFFER)
        if "Drift" in name: f *= (1 + float(np.mean([g[x] for x in pri]))) ** max(float(np.mean([dur[x] for x in pri])) - 6, 0)
        e = p / f - 1; row[f"e{k}"] = pct(e); errs.append(e)
    row.update({"broken": sum(e < 0 for e in errs), "avg_abs_error": pct(np.mean([abs(e) for e in errs]))})
    dev.append(row)
write("development", dev, ["test", "variant", "e2015", "e2018", "e2022", "e2026", "broken", "avg_abs_error"])

# ── 5. Current levels ────────────────────────────────────────────────────────
k_now = K["2026"]; p_now = float(price[END]); rp_now = float(rp[END]); f_now = rp_now * k_now
tmm_k = ratio(tmm, "2022"); tmm_floor = float(tmm[END]) * tmm_k
rp_90 = float(rp[END - pd.Timedelta(days=90)])
monthly = (rp_now / rp_90) ** (30.44 / 90) - 1
levels = [
    {"level": "BTC price", "value": round(p_now, 0), "vs_price": 0.0,
     "note": f"blockchain.info daily price, {END.date()}"},
    {"level": "Realized price", "value": round(rp_now, 0), "vs_price": pct(rp_now / p_now - 1),
     "note": "Average price at which every coin last moved"},
    {"level": "Live floor", "value": round(f_now, 0), "vs_price": pct(f_now / p_now - 1),
     "note": f"Realized price x {k_now:.3f} (2022 bottom ratio)"},
    {"level": "Planning floor", "value": round(f_now * (1 - BUFFER), 0), "vs_price": pct(f_now * (1 - BUFFER) / p_now - 1),
     "note": "Live floor minus 10%; a daily close below it means the model failed this cycle"},
    {"level": "True market mean floor", "value": round(tmm_floor, 0), "vs_price": pct(tmm_floor / p_now - 1),
     "note": f"Cross-check: true market mean x {tmm_k:.3f} (2022 bottom ratio)"},
    {"level": "Low so far this bear", "value": round(bottom("2026")[1], 0), "vs_price": pct(bottom("2026")[1] / p_now - 1),
     "note": f"Daily close on {bottom('2026')[0].date()}"},
]
write("levels", levels, ["level", "value", "vs_price", "note"])

# ── 6. What-if: floor path if cost basis keeps drifting at the last 90 days' pace ──
proj = []
for mth in range(0, 7):
    proj.append({"months_ahead": mth, "date": str((END + pd.DateOffset(months=mth)).date()),
                 "live_floor_flat": round(f_now, 0), "live_floor_recent_drift": round(f_now * (1 + monthly) ** mth, 0),
                 "planning_floor_recent_drift": round(f_now * (1 + monthly) ** mth * (1 - BUFFER), 0)})
write("projection", proj, ["months_ahead", "date", "live_floor_flat", "live_floor_recent_drift", "planning_floor_recent_drift"],
      [{"label": "Recent drift", "value": f"{monthly:+.2%} per month (realized price, last 90 days)"}])

# ── 7. Status band + daily floor log (the site's "progress" history) ───────
gap = p_now / f_now - 1
if p_now < f_now * (1 - BUFFER):
    band, text = "model_failed", "Below the planning floor: the model has failed this cycle"
elif p_now < f_now:
    band, text = "below_live", "Below the live floor (never happened in a past bear)"
elif gap < NEAR:
    band, text = "near", f"Within {NEAR:.0%} of the live floor"
else:
    band, text = "above", "Above the floor"
status = {"date": str(END.date()), "price": round(p_now, 2), "realized_price": round(rp_now, 2), "k": round(k_now, 4),
          "live_floor": round(f_now, 2), "planning_floor": round(f_now * (1 - BUFFER), 2), "tmm_floor": round(tmm_floor, 2),
          "gap_to_live_floor": round(gap, 4), "band": band, "band_text": text, "near_threshold": NEAR, "buffer": BUFFER,
          "cycle_low": round(bottom("2026")[1], 2), "cycle_low_date": str(bottom("2026")[0].date()),
          "top_date": BEARS["2026"][0], "built_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
with open(OUT + "status.json", "w") as fh:
    json.dump(status, fh, indent=1)

log_path = OUT + "floor_log.json"
try:
    log = json.load(open(log_path))
except Exception:
    log = []
log = [r for r in log if r.get("date") != status["date"]]
log.append({k: status[k] for k in ("date", "price", "realized_price", "live_floor", "planning_floor", "tmm_floor", "gap_to_live_floor", "band")})
log.sort(key=lambda r: r["date"])
with open(log_path, "w") as fh:
    json.dump(log, fh, indent=1)

# Daily series for the current bear (for the zoomed chart)
cur = []
for d in pd.date_range(BEARS["2026"][0], END):
    if np.isfinite(price[d]) and np.isfinite(rp[d]):
        cur.append({"date": str(d.date()), "price": round(float(price[d]), 2),
                    "live_floor": round(float(rp[d] * K["2026"]), 2),
                    "planning_floor": round(float(rp[d] * K["2026"] * (1 - BUFFER)), 2)})
write("current_bear", cur, ["date", "price", "live_floor", "planning_floor"])

# Full daily history in compact column form (the site's adjustable-range chart)
daily = {"date": [], "price": [], "live_floor": [], "planning_floor": []}
for d in pd.date_range(BEARS["2015"][0], END):
    if np.isfinite(price[d]) and np.isfinite(rp[d]) and np.isfinite(kt[d]):
        f = float(rp[d] * kt[d])
        daily["date"].append(str(d.date())); daily["price"].append(round(float(price[d]), 2))
        daily["live_floor"].append(round(f, 2)); daily["planning_floor"].append(round(f * (1 - BUFFER), 2))
with open(OUT + "floor_daily.json", "w") as fh:
    json.dump(daily, fh, separators=(",", ":"))

print(json.dumps(status, indent=1))
