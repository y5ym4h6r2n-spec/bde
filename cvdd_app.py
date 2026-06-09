"""
BDE On-Chain Floor Dashboard
=============================
Long-term Bitcoin price floor indicators, computed entirely from
Binance price data — no external API keys required.

Indicators
----------
  200-Week MA      — the most widely watched long-term floor; every major
                     bear market bottom has found support near this line.
  Realised Price*  — 365-day SMA proxy for average holder cost basis.
  Power Law Floor  — lower 1-sigma bound of the log-linear power law fit.

* True Realised Price requires on-chain UTXO data (Glassnode paid tier).
  The 365-day SMA is a close proxy that correlates well in bear markets.

Run:
    streamlit run cvdd_app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.data_loader import load_btc
from utils.indicators  import calc_200wma, calc_sma, calc_power_law_deviation

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Floor Models · BDE",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Design tokens ─────────────────────────────────────────────────────────────

C_BG      = "#080c14"
C_SURFACE = "rgba(15,23,42,0.8)"
C_BORDER  = "rgba(255,255,255,0.07)"
C_TEXT    = "#e2e8f0"
C_MUTED   = "#64748b"
C_TEAL    = "#26c6da"
C_GREEN   = "#10b981"
C_AMBER   = "#f59e0b"
C_RED     = "#ef4444"
C_PURPLE  = "#8b5cf6"

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', system-ui, sans-serif !important;
    background-color: {C_BG} !important;
    color: {C_TEXT};
}}
#MainMenu, footer, header {{ visibility: hidden; }}
[data-testid="collapsedControl"] {{ visibility: visible !important; }}
.block-container {{ padding-top: 1.5rem !important; max-width: 100% !important; }}

.glass {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 16px;
    backdrop-filter: blur(12px);
    padding: 20px 24px;
    margin-bottom: 12px;
}}
.stat-label {{
    font-size: 0.65rem; font-weight: 600;
    letter-spacing: 0.10em; text-transform: uppercase;
    color: {C_MUTED}; margin-bottom: 4px;
}}
.stat-value {{
    font-size: 1.7rem; font-weight: 700;
    font-variant-numeric: tabular-nums; line-height: 1.1;
}}
.stat-sub {{ font-size: 0.72rem; color: {C_MUTED}; margin-top: 3px; }}
.page-title {{ font-size: 1.05rem; font-weight: 700; letter-spacing: 0.04em; }}
.page-sub   {{ font-size: 0.75rem; color: {C_MUTED}; margin-top: 2px; }}
</style>
""", unsafe_allow_html=True)

# ── Data ──────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    btc   = load_btc()
    close = btc["Close"]

    wma200 = calc_200wma(close)                    # 200-week MA (1400-day)
    rp     = calc_sma(close, 365)                  # Realized Price proxy
    origin = pd.Timestamp("2009-01-03")
    days   = (close.index - origin).days.astype(float)

    # Power Law floor: fit on full history, take lower 1-sigma band
    valid  = days > 0
    lx     = np.where(valid, np.log(days), np.nan)
    ly     = np.log(close.values.astype(float))
    mask   = valid & np.isfinite(ly)
    b, a   = np.polyfit(lx[mask], ly[mask], 1)
    fitted = a + b * lx
    resid  = ly - fitted
    std    = np.nanstd(resid)
    pl_floor = np.exp(fitted - std)                # -1 sigma
    pl_floor = pd.Series(pl_floor, index=close.index)

    df = pd.DataFrame({
        "price":    close,
        "wma200":   wma200,
        "rp_proxy": rp,
        "pl_floor": pl_floor,
    }).dropna(subset=["wma200"])

    # Ratios vs 200WMA (primary floor)
    df["ratio"] = df["price"] / df["wma200"]
    return df

# ── Load ──────────────────────────────────────────────────────────────────────

with st.spinner("Loading Binance data…"):
    try:
        df = load_data()
        load_ok = True
    except Exception as exc:
        load_ok  = False
        err_msg  = str(exc)

# ── Header ────────────────────────────────────────────────────────────────────

c_hdr, c_btn = st.columns([6, 1])
with c_hdr:
    st.markdown("""
    <div class="page-title">₿ &nbsp;Bitcoin Long-Term Floor Models</div>
    <div class="page-sub">200-Week MA · Realised Price Proxy · Power Law Floor &nbsp;·&nbsp; Binance data, no API keys</div>
    """, unsafe_allow_html=True)
with c_btn:
    if st.button("⟳ Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)

if not load_ok:
    st.error(f"Failed to load data: {err_msg}")
    st.stop()

# ── Stats ─────────────────────────────────────────────────────────────────────

last      = df.iloc[-1]
price     = last["price"]
wma       = last["wma200"]
rp        = last["rp_proxy"]
pl        = last["pl_floor"]
ratio     = last["ratio"]

atl_ratio = df["ratio"].min()
atl_date  = df["ratio"].idxmin().strftime("%b %d, %Y")

def fmt_price(v):
    return f"${v:,.0f}" if v >= 1000 else f"${v:.2f}"

def zone(r):
    if r < 1.0: return ("BELOW 200WMA", C_GREEN,  "Every major bottom has held this level")
    if r < 2.0: return ("NEAR FLOOR",   C_TEAL,   "Within 2× floor — historically cheap")
    if r < 4.0: return ("BULL RANGE",   C_AMBER,  "Normal bull market territory")
    return              ("EXTENDED",    C_RED,     "Well above floor — historically cautious")

zlabel, zcolor, zdesc = zone(ratio)

c1, c2, c3, c4, c5 = st.columns(5)

def stat_card(col, label, value, color, sub):
    col.markdown(f"""
    <div class="glass">
      <div class="stat-label">{label}</div>
      <div class="stat-value" style="color:{color}">{value}</div>
      <div class="stat-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)

stat_card(c1, "BTC Price",      fmt_price(price),    C_TEXT,   "Current · Binance")
stat_card(c2, "200-Week MA",    fmt_price(wma),      C_TEAL,   "Primary floor model")
stat_card(c3, "Realised Price", fmt_price(rp),       C_PURPLE, "365-day SMA proxy")
stat_card(c4, "Price / 200WMA", f"{ratio:.2f}×", zcolor, f"{zlabel} — {zdesc}")
stat_card(c5, "ATL Ratio",      f"{atl_ratio:.2f}×", C_GREEN, atl_date)

# ── Range + floor toggles ─────────────────────────────────────────────────────

rc, tc = st.columns([3, 5])
with rc:
    range_opt = st.radio("Range", ["3Y", "5Y", "All"], index=2,
                         horizontal=True, label_visibility="collapsed")
with tc:
    show_rp  = st.checkbox("Realised Price proxy",  value=True)
    show_pl  = st.checkbox("Power Law floor",        value=True)
    show_buy = st.checkbox("Highlight buy zone (price ≤ 200WMA)", value=True)

cutoffs = {"3Y": 3, "5Y": 5, "All": None}
yrs = cutoffs[range_opt]
plot_df = df[df.index >= pd.Timestamp.now() - pd.DateOffset(years=yrs)] if yrs else df

# ── Chart ─────────────────────────────────────────────────────────────────────

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=plot_df.index, y=plot_df["price"],
    name="BTC Price", line=dict(color="#e2e8f0", width=1.2),
    hovertemplate="%{x|%b %d, %Y}<br>Price: $%{y:,.0f}<extra></extra>",
))

fig.add_trace(go.Scatter(
    x=plot_df.index, y=plot_df["wma200"],
    name="200-Week MA", line=dict(color=C_TEAL, width=2, dash="dot"),
    hovertemplate="%{x|%b %d, %Y}<br>200WMA: $%{y:,.0f}<extra></extra>",
))

if show_rp:
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["rp_proxy"],
        name="Realised Price (proxy)", line=dict(color=C_PURPLE, width=1.5, dash="dash"),
        hovertemplate="%{x|%b %d, %Y}<br>RP proxy: $%{y:,.0f}<extra></extra>",
    ))

if show_pl:
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["pl_floor"],
        name="Power Law floor (−1σ)", line=dict(color=C_AMBER, width=1.5, dash="longdash"),
        hovertemplate="%{x|%b %d, %Y}<br>PL floor: $%{y:,.0f}<extra></extra>",
    ))

if show_buy:
    bz = plot_df[plot_df["price"] <= plot_df["wma200"]]
    if not bz.empty:
        fig.add_trace(go.Scatter(
            x=bz.index, y=bz["price"],
            name="Price ≤ 200WMA",
            mode="markers",
            marker=dict(color=C_GREEN, size=5, opacity=0.8),
            hovertemplate="%{x|%b %d, %Y}<br>$%{y:,.0f}<extra>Buy zone</extra>",
        ))

fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.6)",
    font=dict(family="Inter, system-ui, sans-serif", color="#94a3b8", size=11),
    height=520,
    margin=dict(l=10, r=10, t=10, b=10),
    yaxis=dict(
        type="log", title="Price (USD, log scale)",
        gridcolor="rgba(255,255,255,0.05)",
        tickformat="$,.0f", side="right",
    ),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.05)",
        showspikes=True, spikecolor="rgba(255,255,255,0.15)", spikethickness=1,
    ),
    legend=dict(
        orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
        bgcolor="rgba(0,0,0,0)", font=dict(size=11),
    ),
    hovermode="x unified",
)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ── Historical buy-zone table ──────────────────────────────────────────────────

with st.expander("📊  Historical buy-zone touches (Price ≤ 200WMA)", expanded=False):
    bz_all = df[df["price"] <= df["wma200"]]
    if bz_all.empty:
        st.info("No buy-zone touches in history.")
    else:
        dates  = bz_all.index.sort_values()
        events = []
        start  = prev = dates[0]
        for d in dates[1:]:
            if (d - prev).days > 30:
                events.append((start, prev))
                start = d
            prev = d
        events.append((start, prev))

        rows = []
        for s, e in events:
            w     = df.loc[s:e]
            li    = w["price"].idxmin()
            rows.append({
                "Period":          f"{s.strftime('%Y-%m-%d')} → {e.strftime('%Y-%m-%d')}",
                "Duration (days)": (e - s).days + 1,
                "BTC low":         f"${w['price'].min():,.0f}",
                "200WMA at low":   f"${df.loc[li, 'wma200']:,.0f}",
                "Min ratio":       f"{w['ratio'].min():.3f}×",
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown(
    f"<div style='font-size:0.7rem;color:{C_MUTED};margin-top:8px'>"
    f"Data through {df.index[-1].strftime('%b %d, %Y')} · "
    f"Source: Binance public API (no key required) · "
    f"200WMA uses 1400-day window on daily data"
    f"</div>",
    unsafe_allow_html=True,
)
