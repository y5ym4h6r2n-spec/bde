"""
BDE v6 Dashboard — Modernized
================================
Carried over from BDE_v5's dashboard.py as-is (only version labels updated
below). It runs correctly against v6 engines — the action/decision, position,
and every v5-era vote it displays are genuinely computed by v6's logic — but
it does NOT yet display the six v6-only additions (funding rate vote,
ETH/BTC alt-season vote, cycle-relative Power Law Z vote, cycle-relative
Puell vote, the EXCEPTIONAL step-down, or the Fragility-as-booster override).
Those are visible via `python app.py` / `python app.py --date YYYY-MM-DD`
on the command line, or in engines/opportunity.py's and engines/euphoria.py's
__str__ output, until this dashboard gets a proper v6 UI pass.

Run locally:  streamlit run dashboard.py
Rollback:     cp dashboard_stable.py dashboard.py

Design philosophy:
- Controls in sidebar; full-width content area
- Glassmorphism cards throughout
- Inter font, tight typographic hierarchy
- Glow accents keyed to current action (green/red/gray)
- Data-forward: numbers are the hero, chrome is minimal
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.data_loader import load_btc, load_spx, load_dxy
from engines.opportunity import OpportunityEngine
from engines.confirmation import ConfirmationEngine
from engines.fragility import FragilityEngine
from engines.environment import EnvironmentEngine
from engines.decision import DecisionEngine
from engines.euphoria import EuphoriaEngine
from engines.cycle import CycleEngine
from engines.signal_history import load_signal_history
from utils.indicators import calc_200dma, calc_200wma, calc_rsi
from utils.puell_multiple import compute_puell_multiple
from config import (
    SELL_WINDOW_OPEN, SELL_WINDOW_CLOSE,
    BUY_MIN_OPP_SCORE, BUY_MIN_CONF_SCORE,
    RECENT_SIGNAL_ALERT_DAYS,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BDE v6",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Design tokens ─────────────────────────────────────────────────────────────

C_GREEN   = "#10b981"
C_RED     = "#ef4444"
C_AMBER   = "#f59e0b"
C_BLUE    = "#3b82f6"
C_PURPLE  = "#8b5cf6"
C_GRAY    = "#6b7280"
C_CASH    = "#60a5fa"
C_TEAL    = "#14b8a6"

C_BG      = "#080c14"       # near-black page background
C_SURFACE = "rgba(15,23,42,0.8)"    # card surface
C_BORDER  = "rgba(255,255,255,0.07)"

ACTION_COLOR  = {"WAIT": C_GRAY, "BUY": C_GREEN, "SELL": C_RED, "BUY_ALERT": C_PURPLE}
ACTION_ICON   = {"WAIT": "⏸", "BUY": "▲", "SELL": "▼", "BUY_ALERT": "⚡"}
ACTION_LABEL  = {
    "WAIT":      "WAIT",
    "BUY":       "BUY",
    "SELL":      "SELL",
    "BUY_ALERT": "ALERT",
}

PHASE_META = {
    "ACCUMULATION": {"fg": C_BLUE,   "bg": "rgba(59,130,246,0.06)",  "band": "rgba(59,130,246,0.12)"},
    "BULL_RUN":     {"fg": C_AMBER,  "bg": "rgba(245,158,11,0.07)",  "band": "rgba(245,158,11,0.14)"},
    "DISTRIBUTION": {"fg": C_RED,    "bg": "rgba(239,68,68,0.07)",   "band": "rgba(239,68,68,0.13)"},
    "BEAR_MARKET":  {"fg": C_PURPLE, "bg": "rgba(139,92,246,0.06)",  "band": "rgba(139,92,246,0.12)"},
    "UNKNOWN":      {"fg": C_GRAY,   "bg": "rgba(107,114,128,0.05)", "band": "rgba(0,0,0,0)"},
}
OPP_COLOR  = {"NONE": C_GRAY, "WEAK": C_PURPLE, "MODERATE": C_AMBER, "STRONG": C_GREEN, "EXCEPTIONAL": "#34d399"}
CONF_COLOR = {"CONFIRMED": C_GREEN, "DEVELOPING": C_AMBER, "EARLY": C_PURPLE, "NO_SIGNAL": C_GRAY}

# CYCLE_TOPS is built dynamically inside main() from the CycleEngine — no hardcoding.
_CMP_COLORS = ["#38bdf8", "#e879f9", "#a3e635", "#f97316", "#fb923c", "#34d399"]

# ── Global CSS ────────────────────────────────────────────────────────────────

def _css(action_color: str = C_GRAY) -> str:
    glow = action_color
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"], .stApp {{
    font-family: 'Inter', system-ui, sans-serif !important;
    background-color: {C_BG} !important;
    color: #e2e8f0;
}}

/* Hide Streamlit chrome but keep sidebar toggle visible */
#MainMenu {{ visibility: hidden; }}
footer {{ visibility: hidden; }}
header {{ visibility: hidden; }}
[data-testid="collapsedControl"] {{ visibility: visible !important; }}
button[kind="header"] {{ visibility: visible !important; }}
.block-container {{ padding-top: 1.5rem !important; padding-bottom: 2rem !important; max-width: 100% !important; }}

/* ── Glassmorphism card ── */
.glass {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 16px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    padding: 20px 24px;
    margin-bottom: 12px;
}}

/* ── Action hero ── */
.action-hero {{
    background: linear-gradient(135deg, {glow}0d 0%, {C_SURFACE} 60%);
    border: 1.5px solid {glow}50;
    border-radius: 20px;
    box-shadow: 0 0 40px {glow}18, inset 0 1px 0 rgba(255,255,255,0.06);
    padding: 28px 32px;
    text-align: center;
    margin-bottom: 12px;
}}
.action-hero-text {{
    font-size: 3.4rem;
    font-weight: 900;
    letter-spacing: 0.08em;
    color: {glow};
    text-shadow: 0 0 24px {glow}70;
    line-height: 1;
}}
.action-hero-sub {{
    font-size: 0.9rem;
    color: #94a3b8;
    margin-top: 8px;
    font-weight: 400;
    letter-spacing: 0.02em;
}}
.action-hero-reason {{
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 6px;
    line-height: 1.6;
}}

/* ── Position card ── */
.pos-long {{
    background: linear-gradient(135deg, {C_GREEN}10 0%, {C_SURFACE} 70%);
    border: 1px solid {C_GREEN}40;
    border-left: 3px solid {C_GREEN};
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 12px;
}}
.pos-cash {{
    background: linear-gradient(135deg, {C_CASH}10 0%, {C_SURFACE} 70%);
    border: 1px solid {C_CASH}30;
    border-left: 3px solid {C_CASH};
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 12px;
}}
.pos-label {{ font-size: 1.1rem; font-weight: 800; letter-spacing: 0.06em; }}
.pos-meta  {{ font-size: 0.78rem; color: #64748b; margin-top: 4px; }}

/* ── Metric card ── */
.metric-card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 12px;
    padding: 14px 16px;
    text-align: center;
}}
.metric-val  {{ font-size: 1.45rem; font-weight: 800; line-height: 1.1; }}
.metric-lbl  {{ font-size: 0.68rem; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.06em; }}
.metric-delta{{ font-size: 0.75rem; margin-top: 2px; }}

/* ── Stat card (performance) ── */
.stat-card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    text-align: center;
}}
.stat-val {{ font-size: 1.5rem; font-weight: 800; }}
.stat-lbl {{ font-size: 0.68rem; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }}

/* ── Vote row ── */
.vote-yes {{ color: {C_GREEN}; font-weight: 700; }}
.vote-no  {{ color: #374151; }}
.vote-na  {{ color: #4b5563; font-style: italic; }}
.hostile  {{ color: {C_RED}; font-weight: 600; font-size: 0.75rem; }}
.ok       {{ color: {C_GREEN}; font-size: 0.75rem; }}

/* ── Phase badge ── */
.phase-badge {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 12px; border-radius: 999px;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.07em;
}}

/* ── Progress bar override ── */
.stProgress > div > div > div > div {{ border-radius: 999px; }}

/* ── Section heading ── */
.section-head {{
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #475569;
    margin-bottom: 12px; margin-top: 4px;
}}

/* ── Divider ── */
hr {{ border-color: {C_BORDER} !important; margin: 24px 0 !important; }}


/* ── Alert banners ── */
.alert-buy {{
    background: linear-gradient(135deg, #022c22 0%, #064e3b 100%);
    border: 1px solid {C_GREEN}50;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
}}
.alert-emrg {{
    background: linear-gradient(135deg, #1e1b4b 0%, #2d1b69 100%);
    border: 1px solid {C_PURPLE}50;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
}}
.alert-sell {{
    background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%);
    border: 1px solid {C_RED}50;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
}}

/* ── Streamlit tab tweaks ── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    background: transparent;
    border-bottom: 1px solid {C_BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 8px 8px 0 0;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 8px 16px;
    color: #64748b;
    background: transparent;
}}
.stTabs [aria-selected="true"] {{
    background: {C_SURFACE} !important;
    color: #e2e8f0 !important;
    border-bottom: 2px solid {glow} !important;
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: #1e293b; border-radius: 999px; }}
</style>"""


# ── Utilities ─────────────────────────────────────────────────────────────────

def hex_to_rgba(hex_color: str, alpha: float = 0.12) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def vote_icon(v):
    if v is True:  return '<span class="vote-yes">✓</span>'
    if v is None:  return '<span class="vote-na">—</span>'
    return '<span class="vote-no">✗</span>'

def hostile_badge(v):
    return '<span class="hostile">HOSTILE</span>' if v else '<span class="ok">ok</span>'


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_all_data():
    return load_btc(), load_spx(), load_dxy()

@st.cache_data(ttl=3600)
def run_engines(_btc, _spx, _dxy):
    return (
        OpportunityEngine().fit(_btc),
        ConfirmationEngine().fit(_btc),
        FragilityEngine().fit(_btc, _spx, _dxy),
        EnvironmentEngine().fit(_btc, _spx, _dxy),
        EuphoriaEngine().fit(_btc),
        CycleEngine().fit(_btc),
    )

@st.cache_data(ttl=3600)
def get_signal_history(_btc, _spx, _dxy):
    return load_signal_history(_btc, _spx, _dxy)

@st.cache_data(ttl=3600)
def get_indicators(_btc, _spx, _dxy):
    close = _btc["Close"]
    from utils.indicators import calc_power_law_deviation_walkforward, calc_realized_price_proxy
    try:    puell = compute_puell_multiple(_btc)
    except: puell = pd.Series(dtype=float)
    try:
        from utils.fear_greed import load_fear_greed
        fng = load_fear_greed()["fng_value"].reindex(close.index, method="ffill")
    except: fng = pd.Series(dtype=float)
    return {
        "close":    close,
        "dma200":   calc_200dma(close),
        "wma200":   calc_200wma(close),
        "rsi":      calc_rsi(close, 14),
        "plz":      calc_power_law_deviation_walkforward(close),
        "puell":    puell,
        "fng":      fng,
        "realized": calc_realized_price_proxy(close, window=365),
    }


def fetch_live_price():
    try:
        import requests
        from datetime import datetime, timezone
        resp = requests.get(
            "https://api.binance.com/api/v3/ticker/price",
            params={"symbol": "BTCUSDT"},
            timeout=10,
        )
        resp.raise_for_status()
        price = float(resp.json()["price"])
        ts_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
        return price, ts_str
    except Exception:
        return None, None


# ── Controls panel (top expander — no sidebar needed) ─────────────────────────

def chart_controls():
    """Horizontal control strip rendered above the price chart."""
    c1, c2, c3 = st.columns([2, 3, 3])
    with c1:
        period = st.radio("Range", ["1Y","2Y","3Y","4Y","All"], index=2,
                          key="chart_range", horizontal=True)
    with c2:
        st.caption("Overlays")
        oc1, oc2, oc3 = st.columns(3)
        show_dma = oc1.checkbox("200 DMA", True)
        show_wma = oc2.checkbox("200 WMA", True)
        show_rp  = oc3.checkbox("Realized price", False)
        oc4, oc5 = st.columns(2)
        show_sig = oc4.checkbox("Signals", True)
    with c3:
        st.caption("Subplots")
        sc1, sc2, sc3 = st.columns(3)
        show_puell = sc1.checkbox("Puell", True)
        show_fng   = sc2.checkbox("Fear & Greed", True)
        show_plz   = sc3.checkbox("Power Law Z", True)
    return dict(period=period, show_dma=show_dma, show_wma=show_wma, show_rp=show_rp,
                show_sig=show_sig,
                show_puell=show_puell, show_fng=show_fng, show_plz=show_plz)


def cmp_controls(cycle_tops: dict):
    """Horizontal control strip rendered above the cycle comparison chart."""
    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    with c1:
        anchor = st.radio("Anchor", ["ath","halving"],
                          format_func=lambda x: "Cycle ATH" if x=="ath" else "Halving date",
                          key="cmp_anchor", horizontal=True)
    with c2:
        days = st.slider("Max days", 100, 600, 400, 50, key="cmp_days")
    with c3:
        band = st.checkbox("Range band", True)
    with c4:
        st.caption("Cycles shown")
        cc = st.columns(len(cycle_tops))
        sel = {k: cc[i].checkbox(v["label"].split("(")[0].strip(), True, key=f"cmp_{k}")
               for i, (k, v) in enumerate(cycle_tops.items())}
    return dict(cmp_anchor=anchor, cmp_days=days, cmp_band=band,
                cmp_sel=[k for k, v in sel.items() if v])


# ── Main price chart ──────────────────────────────────────────────────────────


def build_price_chart(ind, history, opts):
    close = ind["close"]; end = close.index[-1]
    start = end - pd.DateOffset(years={"1Y":1,"2Y":2,"3Y":3,"4Y":4}.get(opts["period"], 99)) \
            if opts["period"] != "All" else close.index[0]

    extras = []
    if opts["show_puell"] and not ind["puell"].empty: extras.append("puell")
    if opts["show_fng"]   and not ind["fng"].empty:   extras.append("fng")
    if opts["show_plz"]   and not ind["plz"].empty:   extras.append("plz")

    n_rows  = 1 + len(extras) + 1
    rsi_h   = 0.13; price_h = 0.54
    ext_h   = (1 - price_h - rsi_h) / max(len(extras), 1) if extras else 0
    heights = [price_h] + [ext_h]*len(extras) + [rsi_h]

    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True,
                        vertical_spacing=0.025, row_heights=heights)

    phase_shapes = []   # phase bands removed

    fig.add_trace(go.Scatter(x=close.index, y=close, name="BTC",
        line=dict(color=C_AMBER, width=2)), row=1, col=1)
    if opts["show_dma"]:
        fig.add_trace(go.Scatter(x=ind["dma200"].index, y=ind["dma200"], name="200DMA",
            line=dict(color=C_BLUE, width=1, dash="dot")), row=1, col=1)
    if opts["show_wma"]:
        fig.add_trace(go.Scatter(x=ind["wma200"].index, y=ind["wma200"], name="200WMA",
            line=dict(color=C_PURPLE, width=1, dash="dash")), row=1, col=1)
    if opts["show_rp"]:
        fig.add_trace(go.Scatter(x=ind["realized"].index, y=ind["realized"], name="Realized",
            line=dict(color=C_TEAL, width=1, dash="longdash")), row=1, col=1)

    if opts["show_sig"]:
        sigs  = history["signals"]
        buys  = [(pd.Timestamp(s["date"]), s["price"]) for s in sigs if s["type"]=="BUY"      and start<=pd.Timestamp(s["date"])<=end]
        alerts= [(pd.Timestamp(s["date"]), s["price"]) for s in sigs if s["type"]=="BUY_ALERT" and start<=pd.Timestamp(s["date"])<=end]
        sells = [(pd.Timestamp(s["date"]), s["price"]) for s in sigs if s["type"]=="SELL"      and start<=pd.Timestamp(s["date"])<=end]
        adds  = [(pd.Timestamp(s["date"]), s["price"]) for s in sigs if s["type"]=="ADD"       and start<=pd.Timestamp(s["date"])<=end]
        for pts, name, color, sym in [
            (buys,  "BUY",   C_GREEN,  "triangle-up"),
            (adds,  "ADD",   C_GREEN,  "diamond"),
            (alerts,"Alert", C_PURPLE, "triangle-up"),
            (sells, "SELL",  C_RED,    "triangle-down"),
        ]:
            if pts:
                fig.add_trace(go.Scatter(
                    x=[d for d,_ in pts], y=[p for _,p in pts], mode="markers", name=name,
                    marker=dict(symbol=sym, size=12, color=color, line=dict(color="white",width=1)),
                    text=[f"{name} ${p:,.0f}" for _,p in pts],
                    hovertemplate="%{text}<br>%{x}<extra></extra>",
                ), row=1, col=1)

    vis = close.loc[start:end]
    fig.update_yaxes(type="log", range=[np.log10(vis.min()*0.88), np.log10(vis.max()*1.12)], row=1, col=1)

    cur = 2
    subplot_cfg = [
        ("puell", ind["puell"], "Puell", C_TEAL,   [(0.5, C_GREEN),(2.0, C_RED)]),
        ("fng",   ind["fng"],   "F&G",   C_AMBER,  [(20,  C_GREEN),(70,  C_RED)]),
        ("plz",   ind["plz"],   "PL Z",  C_PURPLE, [(-1.0,C_GREEN),(2.0, C_RED),(0.0,C_GRAY)]),
    ]
    for key, series, label, color, hlines in subplot_cfg:
        if key not in extras: continue
        kw = {"fill":"tozeroy","fillcolor":hex_to_rgba(color,0.07)} if key=="fng" else {}
        fig.add_trace(go.Scatter(x=series.index, y=series, name=label,
            line=dict(color=color, width=1), **kw), row=cur, col=1)
        for y_val, lcolor in hlines:
            fig.add_hline(y=y_val, line=dict(color=lcolor, width=0.6, dash="dot"), row=cur, col=1)
        if key=="fng":
            fig.update_yaxes(range=[0,100], row=cur, col=1)
        fig.update_yaxes(title_text=label, title_font=dict(size=9), tickfont=dict(size=8), row=cur, col=1)
        cur += 1

    rsi_row = cur
    fig.add_trace(go.Scatter(x=ind["rsi"].index, y=ind["rsi"], name="RSI",
        line=dict(color="#a78bfa", width=1)), row=rsi_row, col=1)
    fig.add_hline(y=70, line=dict(color=C_RED, width=0.6, dash="dot"), row=rsi_row, col=1)
    fig.add_hline(y=30, line=dict(color=C_GREEN, width=0.6, dash="dot"), row=rsi_row, col=1)
    fig.update_yaxes(range=[0,100], title_text="RSI", title_font=dict(size=9),
                     tickfont=dict(size=8), row=rsi_row, col=1)

    for r in range(2, n_rows+1):
        fig.update_xaxes(showgrid=False, range=[start,end], row=r, col=1)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.03)", row=r, col=1)

    fig.update_layout(
        height=440 + 100*len(extras),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0,
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=0, r=0, t=8, b=0),
        hovermode="x unified",
        xaxis=dict(showgrid=False, range=[start, end], zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", zeroline=False),
        shapes=phase_shapes,
    )
    return fig


# ── Sparkline ─────────────────────────────────────────────────────────────────

def sparkline(series, color, height=72, ref=None):
    s = series.iloc[-365:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s,
        line=dict(color=color, width=1.5),
        fill="tozeroy", fillcolor=hex_to_rgba(color, 0.1)))
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color="#475569", width=0.8, dash="dot"))
    fig.update_layout(height=height, margin=dict(l=0,r=0,t=0,b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=8), zeroline=False),
        showlegend=False)
    return fig


# ── Signal proximity ──────────────────────────────────────────────────────────

def signal_proximity(o, c, eu, cy, position, suppressors=None):
    opp_score  = {"NONE":0,"WEAK":1,"MODERATE":2,"STRONG":3,"EXCEPTIONAL":4}[o.opportunity_level]
    conf_score = {"NO_SIGNAL":0,"EARLY":1,"DEVELOPING":2,"CONFIRMED":3}[c.state]
    if position == "FLAT":
        score = min(opp_score/BUY_MIN_OPP_SCORE, conf_score/BUY_MIN_CONF_SCORE, 1.0)
        opp_needs  = ["NONE","WEAK","MODERATE","STRONG","EXCEPTIONAL"][BUY_MIN_OPP_SCORE]
        conf_needs = ["NO_SIGNAL","EARLY","DEVELOPING","CONFIRMED"][BUY_MIN_CONF_SCORE]
        opp_str  = f"Opp {o.opportunity_level} ✓" if opp_score  >= BUY_MIN_OPP_SCORE  else f"Opp {o.opportunity_level} (need {opp_needs})"
        conf_str = f"Conf {c.state} ✓"            if conf_score >= BUY_MIN_CONF_SCORE else f"Conf {c.state} (need {conf_needs})"
        if suppressors:
            # Conditions met but suppressed — show what's blocking
            score = 0.85   # near-full but not complete, visually distinct
            color = C_AMBER; direction = "⏸ WAIT"
            label = f"{opp_str}  ·  {conf_str}  ·  Blocked: {suppressors[0]}"
        else:
            color = C_GREEN; direction = "▲ BUY"
            label = f"{opp_str}  ·  {conf_str}"
    else:
        dsh = cy.days_since_halving if cy else 0
        if dsh < SELL_WINDOW_OPEN:
            score = 0.0; color = C_AMBER; direction = "▼ SELL"
            label = f"Sell window opens day {SELL_WINDOW_OPEN}  ·  {SELL_WINDOW_OPEN-dsh}d away"
        elif dsh > SELL_WINDOW_CLOSE:
            score = 1.0; color = C_RED; direction = "▼ SELL"
            label = f"⚠ Sell window expired ({dsh}d > {SELL_WINDOW_CLOSE}d)"
        else:
            evotes = eu.votes_yes if eu else 0
            score  = min(((dsh-SELL_WINDOW_OPEN)/(SELL_WINDOW_CLOSE-SELL_WINDOW_OPEN) + evotes/4)/2, 1.0)
            color  = C_RED if score > 0.65 else C_AMBER; direction = "▼ SELL"
            label  = (f"Day {dsh} post-halving  ·  {SELL_WINDOW_CLOSE-dsh}d left in window  ·  "
                      f"Euphoria {evotes}/4  ·  "
                      f"{'Top confirmed ✓' if cy and cy.top_confirmed_date else 'Awaiting top'}")
    return score, label, color, direction


# ── Engine detail tabs ────────────────────────────────────────────────────────

def engine_tabs(o, c, f, e, eu, cy, ind):
    tabs = st.tabs(["📊 Opportunity","✅ Confirmation","🌡 Fragility","🌐 Environment","🔥 Euphoria","🔄 Cycle"])

    with tabs[0]:
        oc = OPP_COLOR.get(o.opportunity_level, C_GRAY)
        l, r = st.columns([3,2])
        with l:
            st.markdown(
                f'<span style="font-size:1.25rem;font-weight:800;color:{oc}">{o.opportunity_level}</span>'
                f' <span style="color:#475569;font-size:0.82rem">{o.votes_yes}/{o.votes_available} votes</span>',
                unsafe_allow_html=True)
            st.progress(o.votes_yes / max(o.votes_available,1))
            for lbl, val, vote in [
                ("Power Law Z (context)", f"{o.power_law_z:.2f}",                            None),
                ("ATH Drawdown",  f"{o.ath_drawdown_pct:.1%}",                               None),
                ("RP (365d SMA)", f"${o.realized_price:,.0f}",                               None),
                ("RP depth",      f"{o.realized_depth_pct:.1%}",                             None),
                ("RP time/depth", f"{o.realized_below_pct:.0%} of 200d below · {o.realized_depth_pct:.0%}", o.realized_duration_vote),
                ("200 WMA",       f"${o.wma_200:,.0f}",                                      o.wma_200_vote),
                ("Puell",         f"{o.puell_value:.2f}" if o.puell_value else "N/A",        o.puell_vote),
                ("Fear & Greed",  f"{o.fng_value} ({o.fng_label})" if o.fng_value else "N/A",o.fng_vote),
                ("PL Z vs cycle low", f"{o.power_law_z:.2f} / {o.cycle_min_power_law_z:.2f}" if o.cycle_min_power_law_z is not None else "N/A", o.power_law_relative_vote),
                ("Puell vs cycle low", f"{o.puell_value:.2f} / {o.cycle_min_puell:.2f}" if (o.puell_value and o.cycle_min_puell) else "N/A", o.puell_relative_vote),
            ]:
                a,b,c_ = st.columns([3,4,1])
                a.caption(lbl); b.caption(val); c_.markdown(vote_icon(vote), unsafe_allow_html=True)
            st.caption("Context only (not scored since v6.1): "
                       f"14d funding negative: {o.funding_rate_vote} · "
                       f"BTC beating ETH (45d): {o.dominance_vote}")
        with r:
            st.caption("Power Law Z — 1yr"); st.plotly_chart(sparkline(ind["plz"],C_PURPLE,ref=-1.0), use_container_width=True)
            st.caption("Puell — 1yr");       st.plotly_chart(sparkline(ind["puell"],C_TEAL,ref=0.5),  use_container_width=True)

    with tabs[1]:
        cc = CONF_COLOR.get(c.state, C_GRAY)
        l, r = st.columns([3,2])
        with l:
            st.markdown(
                f'<span style="font-size:1.25rem;font-weight:800;color:{cc}">{c.state}</span>'
                f' <span style="color:#475569;font-size:0.82rem">{c.signal_count}/7 · need {c.min_signals}</span>',
                unsafe_allow_html=True)
            for lbl, active in [("RSI cross >30",c.rsi_cross_30),("RSI recovery zone",c.rsi_recovery_zone),
                                 ("RSI cross >50",c.rsi_cross_50),("Above STH proxy",c.above_sth_proxy),
                                 ("Above 200DMA",c.above_200dma),("Above 200WMA",c.above_200wma),("Higher Low",c.higher_low)]:
                clr = C_GREEN if active else "#374151"
                st.markdown(f'<small><span style="color:{clr}">{"●" if active else "○"}</span>  {lbl}</small>', unsafe_allow_html=True)
            st.caption(f"RSI {c.rsi_daily:.1f}  ·  WRSI {c.weekly_rsi:.1f}  ·  {'Coherent ✓' if c.coherent else 'Incoherent ✗'}")
        with r:
            st.caption("RSI — 1yr"); st.plotly_chart(sparkline(ind["rsi"],C_PURPLE,ref=30), use_container_width=True)

    with tabs[2]:
        ic = {"STABLE":"🟢","CAUTIOUS":"🟡","FRAGILE":"🔴"}
        st.markdown(f'{ic.get(f.state,"⚪")} **{f.state}**  —  {f.hostile_count}/3 hostile')
        st.caption("Hostile macro at bear bottoms confirms deep bear territory — not a suppressor.")
        slope = ((f.dma_200_now/f.dma_200_30d_ago)-1)*100 if f.dma_200_30d_ago else 0
        for lbl, val, h in [("BTC 30d return",f"{f.btc_30d_return:.1%}",f.btc_crash_hostile),
                             ("SPX 90d dd",f"{f.spx_drawdown_90d:.1%}",f.spx_hostile),
                             ("200DMA slope 30d",f"{slope:+.1f}%",f.dma_slope_hostile)]:
            a,b,cc_ = st.columns([3,3,2])
            a.caption(lbl); b.caption(val); cc_.markdown(hostile_badge(h), unsafe_allow_html=True)

    with tabs[3]:
        ie = {"LIQUIDITY_EXPANSION":"🟢","STABLE_EXPANSION":"🟡","RISK_OFF":"🟠","PANIC_DISLOCATION":"🔴"}
        st.markdown(f'{ie.get(e.regime,"⚪")} **{e.regime.replace("_"," ")}**  —  score {e.regime_score}/3')
        for lbl, val, ok in [("SPX trend","Golden Cross ✓" if e.spx_golden_cross else "Death Cross ✗",e.spx_golden_cross),
                              ("DXY",f"{e.dxy_close:.2f} vs 50DMA {e.dxy_50dma:.2f}",not e.dxy_rising),
                              ("BTC vol",f"{e.btc_realized_vol:.0%} ann.",not e.btc_high_vol)]:
            a,b = st.columns([3,5])
            a.caption(lbl)
            b.markdown(f'<small style="color:{C_GREEN if ok else C_RED}">{val}</small>', unsafe_allow_html=True)

    with tabs[4]:
        sc = {"HOLD":C_GREEN,"REDUCE":C_AMBER,"SELL":C_RED}.get(eu.state, C_GRAY)
        l, r = st.columns([3,2])
        with l:
            st.markdown(
                f'<span style="font-size:1.25rem;font-weight:800;color:{sc}">{eu.state}</span>'
                f' <span style="color:#475569;font-size:0.82rem">{eu.votes_yes}/{eu.votes_available} signals</span>',
                unsafe_allow_html=True)
            warn = "⚠ Active" if eu.time_based_warning else f"inactive ({eu.days_since_halving}d)"
            st.caption(f"Time rule: {warn}")
            for lbl, val, peak, fired in [
                ("Power Law Z",f"{eu.power_law_z:.2f}",f"peak {eu.cycle_peak_z:.2f}",eu.power_law_vote),
                ("200DMA ext.",f"{eu.extension_200dma_pct:.0%}",f"peak {eu.cycle_peak_ext:.0%}",eu.extension_200dma_vote),
                ("Weekly RSI",f"{eu.weekly_rsi:.1f}",f"peak {eu.cycle_peak_rsi:.0f}",eu.weekly_rsi_vote),
                ("Realized ×",f"{eu.realized_ratio:.1f}×",f"peak {eu.cycle_peak_ratio:.1f}×",eu.realized_ratio_vote),
                ("Pi Cycle","fired" if eu.pi_cycle_vote else "not fired","",eu.pi_cycle_vote),
            ]:
                clr = C_RED if fired else "#374151"
                pk  = f'<span style="color:#334155;font-size:0.72rem"> ({peak})</span>' if peak else ""
                st.markdown(f'<small><span style="color:{clr}">{"●" if fired else "○"}</span> {lbl}: <span style="color:#94a3b8">{val}</span>{pk}</small>', unsafe_allow_html=True)
            ath_pct = (eu.close/eu.cycle_ath-1) if eu.cycle_ath>0 else 0
            dc = C_AMBER if eu.cycle_divergence_vote else "#374151"
            st.markdown(f'<small style="color:{dc}">{"⚠" if eu.cycle_divergence_vote else "○"} Divergence: {eu.cycle_divergence_count}/4 indicators cooling  ·  ATH ${eu.cycle_ath:,.0f} ({ath_pct:+.1%})</small>', unsafe_allow_html=True)
        with r:
            if not ind["fng"].empty:
                st.caption("Fear & Greed — 1yr"); st.plotly_chart(sparkline(ind["fng"],C_AMBER,ref=70), use_container_width=True)

    with tabs[5]:
        pm = PHASE_META.get(cy.phase, PHASE_META["UNKNOWN"])
        st.markdown(
            f'<span style="font-size:1.25rem;font-weight:800;color:{pm["fg"]}">{cy.phase.replace("_"," ")}</span>'
            f' <span style="color:#475569;font-size:0.82rem">score {cy.cycle_score}/100</span>',
            unsafe_allow_html=True)
        st.caption(f"Halving: {cy.last_halving.date()}  ·  {cy.days_since_halving}d ago")
        if cy.last_top_date:
            st.caption(f"Top: {cy.last_top_date.date()}  ${cy.last_top_price:,.0f}  ({cy.days_since_top}d ago)"
                       + (f"  ·  Confirmed {cy.top_confirmed_date.date()}" if cy.top_confirmed_date else ""))
        dsh = cy.days_since_halving
        if dsh >= SELL_WINDOW_OPEN:
            left = max(SELL_WINDOW_CLOSE-dsh,0)
            pct  = min((dsh-SELL_WINDOW_OPEN)/(SELL_WINDOW_CLOSE-SELL_WINDOW_OPEN),1.0)
            st.caption(f"Sell window day {SELL_WINDOW_OPEN}–{SELL_WINDOW_CLOSE}  ·  {left}d remaining")
            st.progress(pct)


# ── Performance stats ─────────────────────────────────────────────────────────

def render_perf(history):
    s = history.get("stats", {})
    if not s:
        st.caption("Available after the first completed trade cycle."); return
    def card(col, val, lbl, color="white"):
        col.markdown(f'<div class="stat-card"><div class="stat-val" style="color:{color}">{val}</div><div class="stat-lbl">{lbl}</div></div>', unsafe_allow_html=True)
    r1 = st.columns(4)
    card(r1[0], f"{s.get('total_return',0):+.0%}", "Total return",       C_GREEN if s.get('total_return',0)>0 else C_RED)
    card(r1[1], f"{s.get('cagr',0):+.1%}",         "Strategy CAGR")
    card(r1[2], f"{s.get('sharpe',0):.2f}",         "Sharpe (LONG)",     C_GREEN if s.get('sharpe',0)>1.5 else (C_AMBER if s.get('sharpe',0)>0.8 else C_RED))
    card(r1[3], f"{s.get('max_drawdown',0):.1%}",   "Max drawdown",      C_RED)
    st.markdown("")
    r2 = st.columns(4)
    card(r2[0], f"{s.get('bh_cagr',0):+.1%}",  "BTC buy-and-hold CAGR")
    card(r2[1], f"{s.get('win_rate',0):.0%}",   "Win rate")
    card(r2[2], f"{s.get('avg_win',0):+.0%}",   "Avg win")
    card(r2[3], f"{s.get('avg_loss',0):+.0%}",  "Avg loss",  C_RED)
    st.caption(f"{s.get('completed_trades',0)} completed trades  ·  avg {s.get('avg_days_held',0):.0f}d held  ·  small sample")


# ── Detection accuracy ───────────────────────────────────────────────────────

def compute_detection_accuracy(history: dict, btc_close: pd.Series, cyc_e) -> dict:
    """
    Cross-checks every engine detection and every BUY/SELL signal against
    actual price-action extremes, derived entirely from raw price data.

    The key distinction:
      engine top_date/top_price   = retroactive ATH (known only in hindsight)
      top_confirmed_date          = date the algo ACTUALLY locked the top in
      price on confirmed date     = what you'd have acted on — this is what matters

    Same logic for bottoms.  SELL/BUY signals are compared against the true
    price extreme in a tight window around the detected event.
    """
    cycles    = cyc_e.get_confirmed_cycles()
    signals   = history["signals"]
    top_rows  = []
    bot_rows  = []
    buy_rows  = []
    sell_rows = []

    for cyc in cycles:
        top_dt        = cyc["top_date"]
        top_px        = cyc["top"]
        bot_dt        = cyc["bottom_date"]
        bot_px        = cyc["bottom"]
        top_conf_dt   = cyc["top_confirmed_date"]
        bot_conf_dt   = cyc.get("bot_confirmed_date")
        halving       = cyc["halving"]

        # ── Actual ATH: max price from halving to confirmed_top_date + 30d ───
        # Tight window avoids bleeding into the next cycle's run-up.
        ath_win_end   = top_conf_dt + pd.Timedelta(days=30)
        ath_window    = btc_close.loc[halving:ath_win_end]
        if ath_window.empty:
            continue
        actual_top_px = float(ath_window.max())
        actual_top_dt = ath_window.idxmax()

        # Price on confirmation date — what a trader actually acts on
        conf_idx  = btc_close.index.get_indexer([top_conf_dt], method="nearest")[0]
        conf_px   = float(btc_close.iloc[conf_idx])
        top_lag   = (top_conf_dt - actual_top_dt).days
        conf_vs_ath = (conf_px / actual_top_px) - 1

        top_rows.append({
            "Cycle":            f"C{cyc['cycle_num']} ({str(top_dt)[:4]})",
            "Actual ATH":       f"${actual_top_px:,.0f}",
            "ATH date":         str(actual_top_dt.date()),
            "Confirmed date":   str(top_conf_dt.date()),
            "Price at confirm": f"${conf_px:,.0f}",
            "Lag (days)":       top_lag,
            "Miss vs ATH":      f"{conf_vs_ath:+.1%}",
        })

        # ── Actual bear low: min price from ATH date to bot_confirmed_date+30d
        bot_win_end = (bot_conf_dt + pd.Timedelta(days=30)
                       if bot_conf_dt is not None and not pd.isna(bot_conf_dt)
                       else bot_dt + pd.Timedelta(days=180))
        bot_window  = btc_close.loc[actual_top_dt:bot_win_end]
        if bot_window.empty:
            continue
        actual_bot_px = float(bot_window.min())
        actual_bot_dt = bot_window.idxmin()

        if bot_conf_dt is not None and not pd.isna(bot_conf_dt):
            bot_conf_idx = btc_close.index.get_indexer([bot_conf_dt], method="nearest")[0]
            bot_conf_px  = float(btc_close.iloc[bot_conf_idx])
            bot_lag      = (bot_conf_dt - actual_bot_dt).days
            bot_premium  = (bot_conf_px / actual_bot_px) - 1
            bot_rows.append({
                "Cycle":            f"C{cyc['cycle_num']} ({str(bot_dt)[:4]})",
                "Actual low":       f"${actual_bot_px:,.0f}",
                "Low date":         str(actual_bot_dt.date()),
                "Confirmed date":   str(bot_conf_dt.date()),
                "Price at confirm": f"${bot_conf_px:,.0f}",
                "Lag (days)":       bot_lag,
                "Premium vs low":   f"{bot_premium:+.1%}",
            })

        # ── BUY signals vs actual bear low ────────────────────────────────────
        buy_window_end = actual_bot_dt + pd.Timedelta(days=365)
        for sig in signals:
            if sig["type"] != "BUY":
                continue
            sig_dt = pd.Timestamp(sig["date"])
            if not (actual_top_dt <= sig_dt <= buy_window_end):
                continue
            sig_px  = float(sig["price"])
            premium = (sig_px / actual_bot_px) - 1
            lag     = (sig_dt - actual_bot_dt).days
            buy_rows.append({
                "Cycle":      f"C{cyc['cycle_num']}",
                "BUY date":   sig["date"],
                "BUY price":  f"${sig_px:,.0f}",
                "Actual low": f"${actual_bot_px:,.0f}",
                "Low date":   str(actual_bot_dt.date()),
                "Premium":    f"{premium:+.1%}",
                "Timing":     f"{lag:+d}d vs low",
            })

        # ── SELL signals vs actual ATH ────────────────────────────────────────
        sell_window_end = ath_win_end + pd.Timedelta(days=90)
        for sig in signals:
            if sig["type"] != "SELL":
                continue
            sig_dt = pd.Timestamp(sig["date"])
            if not (halving <= sig_dt <= sell_window_end):
                continue
            sig_px = float(sig["price"])
            miss   = (sig_px / actual_top_px) - 1
            lag    = (sig_dt - actual_top_dt).days
            sell_rows.append({
                "Cycle":      f"C{cyc['cycle_num']}",
                "SELL date":  sig["date"],
                "SELL price": f"${sig_px:,.0f}",
                "Actual ATH": f"${actual_top_px:,.0f}",
                "ATH date":   str(actual_top_dt.date()),
                "vs ATH":     f"{miss:+.1%}",
                "Timing":     f"{lag:+d}d vs ATH",
            })

    return dict(top_rows=top_rows, bot_rows=bot_rows,
                buy_rows=buy_rows, sell_rows=sell_rows)




# ── Cycle comparison chart ────────────────────────────────────────────────────

def build_cmp_chart(btc, cy, max_days, show_band, align_to, selected, cycle_tops=None):
    close = btc["Close"]
    tops  = dict(cycle_tops) if cycle_tops else {}

    def anchor(key):
        if align_to == "ath":
            return tops[key]["date"]
        from config import HALVINGS
        td = tops[key]["date"]
        past = [h for h in HALVINGS if h <= td]
        return past[-1] if past else td

    # Current cycle = the most recent top by date
    _sorted_keys = sorted(tops.keys(), key=lambda k: tops[k]["date"])
    _current_key = _sorted_keys[-1] if _sorted_keys else None
    _past_keys   = _sorted_keys[:-1]  # all cycles except the current one

    # Pre-compute past cycles for range band (independent of selection)
    past_idx = {}
    for key in _past_keys:
        if key not in tops: continue
        a = anchor(key)
        if a not in close.index:
            a = close.index[close.index.get_indexer([a], method="nearest")[0]]
        s   = close.loc[a:]
        n   = min(len(s), max_days+1)
        idx = (s.values[:n] / float(close.loc[a])) * 100
        pad = np.full(max_days+1, np.nan); pad[:len(idx)] = idx
        past_idx[key] = pad

    fig = go.Figure()

    for key, meta in tops.items():
        if key not in selected: continue
        a = anchor(key)
        if a not in close.index:
            a = close.index[close.index.get_indexer([a], method="nearest")[0]]
        ap   = float(close.loc[a])
        s    = close.loc[a:]
        curr = (key == _current_key)
        n    = len(s) if curr else min(len(s), max_days+1)
        raw  = s.values[:n]
        idx  = (raw / ap) * 100
        days = list(range(n))
        custom = [
            f"<b>{meta['label']}</b><br>Day {i}<br>Date {s.index[i].strftime('%Y-%m-%d')}<br>"
            f"Indexed {idx[i]:.1f}<br>Price ${raw[i]:,.0f}"
            for i in range(n)
        ]
        fig.add_trace(go.Scatter(
            x=days, y=idx, name=meta["label"], mode="lines",
            line=dict(color=meta["color"], width=2.5 if curr else 1.5),
            opacity=1.0 if curr else 0.8,
            hovertemplate="%{customdata}<extra></extra>", customdata=custom,
        ))
        if curr:
            fig.add_trace(go.Scatter(
                x=[n-1], y=[idx[-1]], mode="markers+text",
                marker=dict(color=meta["color"], size=10, line=dict(color="white",width=1.5)),
                text=[f"  day {n-1}  ·  {idx[-1]:.0f}"],
                textposition="middle right", textfont=dict(color=meta["color"],size=11),
                showlegend=False,
                hovertemplate=f"<b>Today · day {n-1}</b><br>Indexed {idx[-1]:.1f}<br>Price ${raw[-1]:,.0f}<extra></extra>",
            ))

    if show_band and len(past_idx) >= 2:
        mat  = np.vstack(list(past_idx.values()))
        lo   = np.nanmin(mat, axis=0); hi = np.nanmax(mat, axis=0)
        xs   = list(range(max_days+1))
        ok   = ~(np.isnan(lo)|np.isnan(hi))
        xb   = [x for x,v in zip(xs,ok) if v]
        lob  = lo[ok].tolist(); hib = hi[ok].tolist()
        fig.add_trace(go.Scatter(
            x=xb+xb[::-1], y=hib+lob[::-1],
            fill="toself", fillcolor="rgba(200,200,200,0.07)",
            line=dict(color="rgba(0,0,0,0)"),
            name=f"Range: {'/'.join(_past_keys)}", hoverinfo="skip",
        ))

    fig.add_hline(y=100, line=dict(color="rgba(148,163,184,0.4)", dash="dash", width=1),
                  annotation_text="ATH = 100", annotation_position="top left",
                  annotation_font=dict(color="#64748b", size=9))
    fig.add_vrect(x0=300, x1=420, fillcolor="rgba(16,185,129,0.04)", line_width=0,
                  annotation_text="Historical<br>bottom zone", annotation_position="top",
                  annotation_font=dict(color="#6ee7b7", size=9))

    anchor_label = "cycle ATH" if align_to == "ath" else "halving"
    fig.update_layout(
        height=460,
        title=dict(text=f"Cycle comparison — indexed to 100 at {anchor_label}",
                   font=dict(size=13, color="#94a3b8", family="Inter, sans-serif")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter, sans-serif"),
        legend=dict(orientation="v", x=1.01, y=1, xanchor="left", font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)"),
        margin=dict(l=0, r=130, t=40, b=0),
        hovermode="x unified",
        xaxis=dict(title=f"Days since {anchor_label}", showgrid=True,
                   gridcolor="rgba(255,255,255,0.03)", range=[0,max_days]),
        yaxis=dict(title="Indexed to anchor (= 100)", showgrid=True,
                   gridcolor="rgba(255,255,255,0.03)"),
    )
    return fig


# ── Date explorer ─────────────────────────────────────────────────────────────

def date_explorer(btc, opp_e, conf_e, frag_e, env_e, euph_e, cyc_e, history=None):
    st.markdown('<div class="section-head">Date Explorer</div>', unsafe_allow_html=True)
    st.caption("Replay the full engine output for any historical date.")

    # ── Signal reference chips ────────────────────────────────────────────────
    if history:
        sigs = history.get("signals", [])
        # Last BUY and last SELL
        last_buy  = next((s for s in reversed(sigs) if s["type"] == "BUY"),  None)
        last_sell = next((s for s in reversed(sigs) if s["type"] == "SELL"), None)
        chips = []
        if last_buy:
            chips.append(
                f'<span style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.35);'
                f'color:#6ee7b7;border-radius:999px;padding:3px 12px;font-size:0.72rem;font-weight:600;'
                f'margin-right:8px">▲ Last BUY &nbsp;{last_buy["date"]}&nbsp; ${float(last_buy["price"]):,.0f}</span>'
            )
        if last_sell:
            chips.append(
                f'<span style="background:rgba(239,68,68,0.10);border:1px solid rgba(239,68,68,0.30);'
                f'color:#fca5a5;border-radius:999px;padding:3px 12px;font-size:0.72rem;font-weight:600;'
                f'margin-right:8px">▼ Last SELL &nbsp;{last_sell["date"]}&nbsp; ${float(last_sell["price"]):,.0f}</span>'
            )
        if chips:
            st.markdown(
                f'<div style="margin-bottom:10px">{"".join(chips)}'
                f'<span style="font-size:0.68rem;color:#475569"> — enter these dates above to replay</span></div>',
                unsafe_allow_html=True)

    chosen = st.date_input("", value=btc.index[-1].date(),
                           min_value=btc.index[0].date(), max_value=btc.index[-1].date(),
                           key="dexp", label_visibility="collapsed")
    ts = pd.Timestamp(chosen)
    if ts not in btc.index:
        ts = btc.index[btc.index.get_indexer([ts], method="nearest")[0]]
    try:
        o_ = opp_e.evaluate(ts); c_ = conf_e.evaluate(ts)
        f_ = frag_e.evaluate(ts); e_ = env_e.evaluate(ts)
        eu_= euph_e.evaluate(ts); cy_= cyc_e.evaluate(ts)
        # Derive historical position by replaying signals strictly BEFORE chosen
        # date — signals on this exact day are what we want to see fire, so they
        # must not be included in the starting position state.
        hist_pos = "FLAT"
        hist_entry = None
        if history:
            for sig in history.get("signals", []):
                if pd.Timestamp(sig["date"]) >= ts:
                    break
                if sig["type"] == "BUY":
                    hist_pos = "LONG"
                    hist_entry = sig["date"]
                elif sig["type"] == "SELL":
                    hist_pos = "FLAT"
                    hist_entry = None
        d_ = DecisionEngine().decide(o_, c_, f_, e_, eu_, cy_, position=hist_pos,
                                     entry_date=hist_entry)
        ac = ACTION_COLOR.get(d_.action, C_GRAY)
        l, r = st.columns([1,2])
        with l:
            st.markdown(
                f'<div class="action-hero" style="padding:20px 24px">'
                f'<div style="font-size:2rem;font-weight:900;color:{ac}">{ACTION_ICON.get(d_.action,"")} {d_.action}</div>'
                f'<div style="font-size:0.78rem;color:#64748b;margin-top:6px">${o_.close:,.0f}  ·  {o_.opportunity_level}  ·  {c_.state}</div>'
                f'</div>', unsafe_allow_html=True)
            for sup in d_.suppressors:
                st.caption(f"→ {sup}")
        with r:
            for lbl, val in [("Phase", cy_.phase.replace("_"," ")),
                              ("Post-halving", f"{cy_.days_since_halving}d"),
                              ("Opportunity", f"{o_.opportunity_level} ({o_.votes_yes}/{o_.votes_available})"),
                              ("Confirmation",f"{c_.state} ({c_.signal_count}/7)"),
                              ("Power Law Z", f"{o_.power_law_z:.2f}"),
                              ("ATH Drawdown",f"{o_.ath_drawdown_pct:.1%}"),
                              ("Euphoria",    f"{eu_.state} ({eu_.votes_yes}/{eu_.votes_available})"),
                              ("Environment", e_.regime.replace("_"," "))]:
                a,b = st.columns([2,3]); a.caption(lbl); b.caption(val)
    except Exception as ex:
        st.warning(f"Could not evaluate {chosen}: {ex}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import time as _time

    # ── Header ────────────────────────────────────────────────────────────────
    _h_left, _h_right = st.columns([6, 1])
    with _h_left:
        st.markdown(
            "# ₿ BDE  <span style='font-size:0.65rem;color:#475569;font-weight:500'>v6</span>",
            unsafe_allow_html=True,
        )
    with _h_right:
        if st.button("🔄 Refresh", use_container_width=True,
                     help="Re-download the latest BTC/SPX/DXY data and clear caches"):
            try:
                load_btc(refresh=True)
                load_spx(refresh=True)
                load_dxy(refresh=True)
            except Exception as _re:
                st.warning(f"Data refresh hit an issue: {_re}")
            st.cache_data.clear()          # drop cached data, engines, indicators
            for _k in ("lp", "lt", "lt_ts"):
                st.session_state.pop(_k, None)  # force live price re-fetch too
            st.rerun()

    # Load all data
    with st.spinner("Loading…"):
        try:
            btc, spx, dxy = load_all_data()
            opp_e, conf_e, frag_e, env_e, euph_e, cyc_e = run_engines(btc, spx, dxy)
            history = get_signal_history(btc, spx, dxy)
            ind     = get_indicators(btc, spx, dxy)
        except Exception as ex:
            st.error(f"Data load failed: {ex}"); st.stop()

    # ── Auto-fetch live price on first load or when >5 min stale ─────────────
    _stale = (_time.time() - st.session_state.get("lt_ts", 0)) > 300
    if "lp" not in st.session_state or _stale:
        _lp, _lt = fetch_live_price()
        if _lp:
            st.session_state["lp"]    = _lp
            st.session_state["lt"]    = _lt
            st.session_state["lt_ts"] = _time.time()

    live_price = st.session_state.get("lp")
    live_time  = st.session_state.get("lt")

    # ── Live price stats strip ────────────────────────────────────────────────
    if live_price:
        _daily_close = float(btc["Close"].iloc[-1])
        _hist_ath    = float(btc["Close"].max())
        _dma200      = float(ind["dma200"].iloc[-1]) if not ind["dma200"].empty else None
        _wma200      = float(ind["wma200"].iloc[-1]) if not ind["wma200"].empty else None

        _chg_close   = (live_price / _daily_close - 1) * 100
        _dd_ath      = (live_price / _hist_ath   - 1) * 100
        _vs_dma      = (live_price / _dma200      - 1) * 100 if _dma200 else None
        _vs_wma      = (live_price / _wma200      - 1) * 100 if _wma200 else None

        def _pct_color(pct):
            return C_GREEN if pct >= 0 else C_RED

        def _pct_str(pct):
            return f"{'+'if pct>=0 else ''}{pct:.2f}%"

        _box = (
            "display:flex;flex-direction:column;justify-content:center;align-items:center;"
            "padding:10px 14px;background:rgba(255,255,255,0.04);border-radius:8px;"
            "border:1px solid rgba(255,255,255,0.06);text-align:center;"
        )
        _lbl  = "font-size:0.62rem;color:#64748b;font-weight:500;letter-spacing:.06em;margin-bottom:4px"
        _val  = "font-size:1.05rem;font-weight:700;line-height:1.1"
        _sub  = "font-size:0.6rem;color:#475569;margin-top:3px"

        stats = [
            ("vs CLOSE",  _pct_str(_chg_close), _pct_color(_chg_close)),
            ("vs ATH",    _pct_str(_dd_ath),    _pct_color(_dd_ath)),
        ]
        if _vs_dma is not None:
            stats.append(("vs 200DMA", _pct_str(_vs_dma), _pct_color(_vs_dma)))
        if _vs_wma is not None:
            stats.append(("vs 200WMA", _pct_str(_vs_wma), _pct_color(_vs_wma)))
        stats.append(("ATH", f"${_hist_ath:,.0f}", C_GRAY))

        stat_html = "".join(
            f"<div style='{_box}flex:1'>"
            f"<div style='{_lbl}'>{lbl}</div>"
            f"<div style='{_val};color:{col}'>{val}</div>"
            f"</div>"
            for lbl, val, col in stats
        )

        st.markdown(
            f"<div style='display:flex;gap:8px;align-items:stretch;margin-bottom:8px'>"
            f"  <div style='{_box}flex:2'>"
            f"    <div style='{_lbl}'>LIVE PRICE</div>"
            f"    <div style='{_val};font-size:1.2rem;font-weight:800;color:{C_AMBER}'>${live_price:,.0f}</div>"
            f"    <div style='{_sub}'>as of {live_time}</div>"
            f"  </div>"
            f"  {stat_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    o  = opp_e.evaluate();  c  = conf_e.evaluate()
    f  = frag_e.evaluate();  e  = env_e.evaluate()
    eu = euph_e.evaluate();  cy = cyc_e.evaluate()

    position = history["current_position"]["state"]
    d        = DecisionEngine().decide(o, c, f, e, eu, cy, position=position,
                                       entry_date=history["current_position"].get("entry_date"))

    # ── Build cycle_tops from engine (no hardcoding) ──────────────────────────
    cycle_tops = {}
    if cyc_e._tops_df is not None:
        confirmed = (cyc_e._tops_df[cyc_e._tops_df["is_confirmed"]]
                     .drop_duplicates("top_date")
                     .sort_values("top_date"))
        for i, (_, row) in enumerate(confirmed.iterrows()):
            td    = row["top_date"]
            yr    = str(td.year)
            is_last = (i == len(confirmed) - 1)
            label = f"Current  ({td.strftime('%b %Y')} ATH)" if is_last else f"{yr}  ({td.strftime('%b %Y')} ATH)"
            color = _CMP_COLORS[i % len(_CMP_COLORS)]
            cycle_tops[yr] = {"date": td, "label": label, "color": color}

    # Inject CSS keyed to action color
    st.markdown(_css(ACTION_COLOR.get(d.action, C_GRAY)), unsafe_allow_html=True)

    # ── Recent signal alert ───────────────────────────────────────────────────
    today = pd.Timestamp.today().normalize()
    for sig in reversed(history["signals"]):
        sig_date = pd.Timestamp(sig["date"])
        days_ago = (today - sig_date).days
        if days_ago > RECENT_SIGNAL_ALERT_DAYS: break
        if sig["type"] == "BUY":
            st.markdown(f'<div class="alert-buy"><span style="color:{C_GREEN};font-weight:800">▲ BUY SIGNAL — {sig_date.strftime("%Y-%m-%d")}</span><br>'
                        f'<span style="color:#6ee7b7;font-size:0.85rem">{days_ago}d ago at <strong>${sig["price"]:,.0f}</strong>. {"LONG." if position=="LONG" else ""}</span></div>',
                        unsafe_allow_html=True); break
        if sig["type"] == "BUY_ALERT":
            st.markdown(f'<div class="alert-emrg"><span style="color:{C_PURPLE};font-weight:800">⚡ EMERGENCY ALERT — {sig_date.strftime("%Y-%m-%d")}</span><br>'
                        f'<span style="color:#c4b5fd;font-size:0.85rem">{days_ago}d ago at <strong>${sig["price"]:,.0f}</strong>. Informational only.</span></div>',
                        unsafe_allow_html=True); break

    if d.sell_window_expired:
        st.markdown(f'<div class="alert-sell"><span style="color:{C_RED};font-weight:800">⚠ SELL WINDOW EXPIRED</span><br>'
                    f'<span style="color:#fca5a5;font-size:0.85rem">LONG past day {SELL_WINDOW_CLOSE} — automated exit window closed. <strong>Manual review required.</strong></span></div>',
                    unsafe_allow_html=True)

    # ── Header row: position + action ────────────────────────────────────────
    pos_lbl   = "LONG" if position == "LONG" else "CASH"
    pos_color = C_GREEN if position == "LONG" else C_CASH
    pos_class = "pos-long" if position == "LONG" else "pos-cash"

    open_pos = None
    if position == "LONG":
        ep = history["current_position"].get("entry_price")
        ed = history["current_position"].get("entry_date")
        if ep and ed:
            ep = float(ep); ed = pd.Timestamp(ed)
            days_h = (today - ed).days
            pnl    = (o.close / ep) - 1
            pnl_c  = C_GREEN if pnl >= 0 else C_RED
            open_pos = dict(ep=ep, ed=ed, days_h=days_h, pnl=pnl, pnl_c=pnl_c)

    if open_pos:
        pos_detail = (
            f'Entry <strong style="color:#e2e8f0">${open_pos["ep"]:,.0f}</strong>'
            f'&ensp;|&ensp;Since <strong style="color:#e2e8f0">{open_pos["ed"].date()}</strong>'
            f'&ensp;|&ensp;Held <strong style="color:#e2e8f0">{open_pos["days_h"]}d</strong>'
            f'&ensp;|&ensp;P&L <strong style="color:{open_pos["pnl_c"]}">{open_pos["pnl"]:+.1%}</strong>'
            f'&ensp;|&ensp;Now <strong style="color:#e2e8f0">${o.close:,.0f}</strong>'
        )
    else:
        pos_detail = 'Holding cash &ensp;·&ensp; monitoring for next cycle bottom'

    col_pos, col_act = st.columns([3, 2])

    with col_pos:
        st.markdown(
            f'<div class="{pos_class}">'
            f'<div class="pos-label" style="color:{pos_color}">{pos_lbl}</div>'
            f'<div class="pos-meta">{pos_detail}</div>'
            f'</div>',
            unsafe_allow_html=True)

        # Metrics grid
        _close_date = btc.index[-1].strftime("%-d %b %Y")
        metrics = [
            ("BTC",          f"${o.close:,.0f}",                        f"close · {_close_date}",        "white"),
            ("ATH DD",       f"{o.ath_drawdown_pct:.1%}",               "",                              C_RED if o.ath_drawdown_pct < -0.3 else C_AMBER),
            ("PL Z-SCORE",   f"{o.power_law_z:.2f}",                    "",                              C_GREEN if o.power_law_z < -1 else (C_RED if o.power_law_z > 2 else "white")),
            ("F&G",          f"{o.fng_value}" if o.fng_value else "N/A", o.fng_label if o.fng_label else "", "white"),
            ("POST-HALVING", f"{cy.days_since_halving}d",               "",                              "white"),
        ]
        pm = PHASE_META.get(cy.phase, PHASE_META["UNKNOWN"])

        _mbox  = ("display:flex;flex-direction:column;justify-content:center;align-items:center;"
                  "flex:1;padding:14px 10px;background:rgba(255,255,255,0.04);border-radius:10px;"
                  "border:1px solid rgba(255,255,255,0.06);text-align:center;")
        _mlbl  = "font-size:0.62rem;color:#64748b;font-weight:500;letter-spacing:.06em;margin-top:5px"
        _mval  = "font-size:1.25rem;font-weight:800;line-height:1.15"
        _mdelta= "font-size:0.65rem;color:#64748b;margin-top:2px;min-height:0.9rem"

        cards_html = "".join(
            f"<div style='{_mbox}'>"
            f"<div style='{_mval};color:{col}'>{val}</div>"
            f"<div style='{_mdelta}'>{delta}</div>"
            f"<div style='{_mlbl}'>{lbl}</div>"
            f"</div>"
            for lbl, val, delta, col in metrics
        )
        st.markdown(
            f"<div style='display:flex;gap:8px;align-items:stretch;margin-top:8px'>{cards_html}</div>",
            unsafe_allow_html=True,
        )
        # Phase badge
        st.markdown(
            f'<div style="text-align:right;margin-top:6px">'
            f'<span class="phase-badge" style="background:{pm["bg"]};color:{pm["fg"]};border:1px solid {pm["fg"]}30">'
            f'● {cy.phase.replace("_"," ")}'
            f'</span></div>',
            unsafe_allow_html=True)

    with col_act:
        ac    = ACTION_COLOR.get(d.action, C_GRAY)
        icon  = ACTION_ICON.get(d.action, "")
        subs  = {"BUY":"Bear market bottom confirmed — deploy capital","SELL":"Cycle top signal — move to cash"}
        sub   = subs.get(d.action, "Holding · watching for cycle top" if open_pos else "In cash · watching for bear bottom")
        rsn   = f'<div class="action-hero-reason">{" · ".join(d.suppressors)}</div>' if d.suppressors else ""
        st.markdown(
            f'<div class="action-hero">'
            f'<div class="action-hero-text">{icon} {ACTION_LABEL.get(d.action, d.action)}</div>'
            f'<div class="action-hero-sub">{sub}</div>'
            f'{rsn}</div>',
            unsafe_allow_html=True)

        # Proximity bar
        score, prox_lbl, prox_color, direction = signal_proximity(o, c, eu, cy, position, suppressors=d.suppressors)
        st.markdown(
            f'<div style="font-size:0.72rem;color:#64748b;margin:6px 0 2px">'
            f'<span style="color:{prox_color};font-weight:700">{direction}</span>  {prox_lbl}'
            f'</div>',
            unsafe_allow_html=True)
        st.progress(score)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Price chart ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-head">Price History</div>', unsafe_allow_html=True)

    chart_opts = chart_controls()
    fig = build_price_chart(ind, history, chart_opts)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Engine details ────────────────────────────────────────────────────────
    st.markdown('<div class="section-head">Engine Details</div>', unsafe_allow_html=True)
    engine_tabs(o, c, f, e, eu, cy, ind)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Historical performance ────────────────────────────────────────────────
    st.markdown('<div class="section-head">Historical Performance</div>', unsafe_allow_html=True)
    pt, ct, bt, st_, acc = st.tabs(["📈 Statistics","📋 Cycle returns","🟢 Buy signals","🔴 Sell signals","🎯 Accuracy"])

    with pt:
        render_perf(history)

    with ct:
        rows = []
        for t in history["trades"]:
            ey = pd.Timestamp(t["entry_date"]).year
            if not t["open"]:
                rows.append({"Cycle":f"{ey}→{pd.Timestamp(t['exit_date']).year}",
                             "Entry":t["entry_date"],"Buy":f"${t['entry_price']:,.0f}",
                             "Exit":t["exit_date"],"Sell":f"${t['exit_price']:,.0f}",
                             "Return":f"{t['return']:+.0%}","Days":t["days_held"]})
            else:
                live = (o.close/t["entry_price"])-1
                rows.append({"Cycle":f"{ey} (open)","Entry":t["entry_date"],"Buy":f"${t['entry_price']:,.0f}",
                             "Exit":"—","Sell":"—","Return":f"{live:+.0%} unrealised",
                             "Days":(today-pd.Timestamp(t["entry_date"])).days})
        if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with bt:
        brows = sorted([
            {"Date": sig["date"],
             "Entry": f"${sig['price']:,.0f}",
             "Type": "Emergency alert" if sig["type"] == "BUY_ALERT" else "Standard BUY"}
            for sig in history["signals"]
            if sig["type"] in ("BUY", "BUY_ALERT")
        ], key=lambda r: r["Date"])
        if brows:
            st.dataframe(pd.DataFrame(brows), use_container_width=True, hide_index=True)
        else:
            st.caption("No BUY signals recorded yet.")

    with st_:
        srows = sorted([{"Date":sig["date"],"Exit":f"${sig['price']:,.0f}"}
                 for sig in history["signals"] if sig["type"]=="SELL"],
                 key=lambda r: r["Date"])
        if srows: st.dataframe(pd.DataFrame(srows), use_container_width=True, hide_index=True)
        else:     st.caption("No completed SELL signals yet.")

    with acc:
        st.caption(
            "Cross-checks every engine detection and every BUY/SELL signal against "
            "the actual price-action extreme in that window. All values derived from "
            "raw price data — nothing hardcoded."
        )
        _acc = compute_detection_accuracy(history, ind["close"], cyc_e)

        # ── Top detection accuracy ────────────────────────────────────────────
        st.markdown("**Cycle top detection** — engine vs actual ATH")
        if _acc["top_rows"]:
            st.dataframe(pd.DataFrame(_acc["top_rows"]), use_container_width=True, hide_index=True)
        else:
            st.caption("No confirmed tops yet.")
        st.caption(
            "Lag: days from actual ATH to algorithm confirmation. "
            "Price vs ATH: how far below the ATH the confirmed price sits "
            "(always negative — detection requires a drawdown by design)."
        )

        st.divider()

        # ── Bottom detection accuracy ─────────────────────────────────────────
        st.markdown("**Bear bottom detection** — engine vs actual low")
        if _acc["bot_rows"]:
            st.dataframe(pd.DataFrame(_acc["bot_rows"]), use_container_width=True, hide_index=True)
        else:
            st.caption("No confirmed bottoms yet.")
        st.caption(
            "Lag: days from actual bear low to algorithm confirmation. "
            "Price vs low: how far above the actual low the confirmed price sits "
            "(positive — detection requires a subsequent rally by design)."
        )

        st.divider()

        # ── BUY signal accuracy ───────────────────────────────────────────────
        acol1, acol2 = st.columns(2)
        with acol1:
            st.markdown("**BUY signals vs actual bear low**")
            if _acc["buy_rows"]:
                st.dataframe(pd.DataFrame(_acc["buy_rows"]), use_container_width=True, hide_index=True)
            else:
                st.caption("No BUY signals yet.")
            st.caption("Premium: how much above the actual low the BUY fired. Lower = better.")

        with acol2:
            st.markdown("**SELL signals vs actual ATH**")
            if _acc["sell_rows"]:
                st.dataframe(pd.DataFrame(_acc["sell_rows"]), use_container_width=True, hide_index=True)
            else:
                st.caption("No SELL signals yet.")
            st.caption("vs ATH: how far below the ATH the SELL fired. Closer to 0% = better.")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Cycle amplitude — diminishing returns ─────────────────────────────────
    st.markdown('<div class="section-head">Cycle Amplitude — Diminishing Returns</div>', unsafe_allow_html=True)
    st.caption(
        "Ratio-convergence model: each cycle's multiple is a fraction of the previous one, "
        "and that fraction is itself growing toward 1.0 as the market matures. "
        "Tops and bottoms from the engine's walk-forward detection."
    )

    # ── Pull historical cycles from the engine ────────────────────────────────
    _hist_cycles = cyc_e.get_confirmed_cycles()

    _cnums     = [c["cycle_num"] for c in _hist_cycles]
    _multiples = [c["multiple"]  for c in _hist_cycles]
    _prev_top  = _hist_cycles[-1]["top"]

    # ── Ratio-convergence model ───────────────────────────────────────────────
    # r[i] = multiples[i] / multiples[i-1] — how much of the previous cycle's
    # multiple is retained. These ratios are rising (0.225 → 0.378), meaning
    # the decay is slowing. We model this as convergence toward 1.0.
    _ratios = [_multiples[i] / _multiples[i-1] for i in range(1, len(_multiples))]

    # Distance each ratio sits below 1.0
    _dists = [1.0 - r for r in _ratios]   # [0.775, 0.622]

    # How fast distances are shrinking (convergence factor)
    _cf = _dists[-1] / _dists[-2] if len(_dists) >= 2 else 0.8   # observed: 0.803

    # Three scenarios for the next distance (pessimistic → optimistic)
    # Pessimistic:  convergence stalls — ratio stays at last observed value
    # Central:      convergence continues at observed rate
    # Optimistic:   convergence accelerates moderately
    _d_pess = _dists[-1]                    # no improvement
    _d_cent = _dists[-1] * _cf             # observed rate continues
    _d_opt  = _dists[-1] * (_cf * 0.65)   # faster convergence

    _r_pess = 1.0 - _d_pess               # next ratio pessimistic
    _r_cent = 1.0 - _d_cent               # next ratio central
    _r_opt  = 1.0 - _d_opt                # next ratio optimistic

    _m_pess = _multiples[-1] * _r_pess    # C5 multiple pessimistic
    _m_cent = _multiples[-1] * _r_cent    # C5 multiple central
    _m_opt  = _multiples[-1] * _r_opt     # C5 multiple optimistic

    # ── Cycle 5 entry: fully algorithm-derived, no hardcoding ────────────────
    # Priority: confirmed bottom → active LONG position → first BUY signal
    # after the last confirmed top → current price (no signal yet)
    _last_top_date = cy.last_top_date if cy.last_top_date else pd.Timestamp("2000-01-01")

    if cy.last_bottom_price:
        _c5_bot      = cy.last_bottom_price
        _c5_bot_lbl  = f"${_c5_bot:,.0f} (confirmed bottom)"
        _c5_entry    = _c5_bot
    elif position == "LONG" and history["current_position"].get("entry_price"):
        _c5_entry    = float(history["current_position"]["entry_price"])
        _c5_bot      = _c5_entry
        _c5_bot_lbl  = f"${_c5_bot:,.0f} (active position entry)"
    else:
        # First BUY (not alert) that fired after the last confirmed top
        _post_top_buys = [s for s in history["signals"]
                          if s["type"] == "BUY"
                          and pd.Timestamp(s["date"]) > _last_top_date]
        if _post_top_buys:
            _c5_entry    = float(_post_top_buys[0]["price"])
            _c5_bot      = _c5_entry
            _c5_bot_lbl  = f"${_c5_bot:,.0f} (first BUY signal this cycle)"
        else:
            _c5_entry    = o.close
            _c5_bot      = _c5_entry
            _c5_bot_lbl  = f"${_c5_bot:,.0f} (current price — no signal yet)"

    _cur    = o.close
    _unreal = (_cur / _c5_entry) - 1 if _c5_entry else None

    _top_pess = _c5_bot * _m_pess
    _top_cent = _c5_bot * _m_cent
    _top_opt  = _c5_bot * _m_opt

    amp_left, amp_right = st.columns([3, 2])

    with amp_left:
        # ── Left top: multiples chart ─────────────────────────────────────────
        _fig_mult = go.Figure()

        _fig_mult.add_trace(go.Scatter(
            x=_cnums, y=_multiples,
            mode="markers+text",
            marker=dict(size=16, color=C_BLUE, line=dict(color="white", width=1.5)),
            text=[f"{m:.1f}×" for m in _multiples],
            textposition="top center",
            textfont=dict(color="#e2e8f0", size=11),
            name="Historical",
        ))

        # Pessimistic–optimistic band at C5
        _fig_mult.add_trace(go.Scatter(
            x=[5, 5], y=[_m_pess, _m_opt],
            mode="markers",
            marker=dict(size=10, color=C_AMBER, symbol="line-ew-open"),
            showlegend=False,
        ))
        _fig_mult.add_shape(type="line",
            x0=5, x1=5, y0=_m_pess, y1=_m_opt,
            line=dict(color=C_AMBER, width=3))
        _fig_mult.add_trace(go.Scatter(
            x=[5], y=[_m_cent],
            mode="markers+text",
            marker=dict(size=15, color=C_AMBER, symbol="diamond",
                        line=dict(color="white", width=1.5)),
            text=[f"{_m_cent:.1f}×"], textposition="middle right",
            textfont=dict(color=C_AMBER, size=11),
            name=f"C5 central {_m_cent:.1f}×",
        ))
        _fig_mult.add_annotation(
            x=5, y=_m_pess, text=f"{_m_pess:.1f}×  pessimistic",
            showarrow=False, xanchor="left", xshift=8,
            font=dict(size=9, color="#64748b"))
        _fig_mult.add_annotation(
            x=5, y=_m_opt, text=f"{_m_opt:.1f}×  optimistic",
            showarrow=False, xanchor="left", xshift=8,
            font=dict(size=9, color="#64748b"))

        _fig_mult.update_layout(
            yaxis_type="log",
            yaxis_title="Bottom→Top multiple (log scale)",
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)", color="#64748b"),
            xaxis=dict(
                tickvals=[2, 3, 4, 5],
                ticktext=["C2 (2016)", "C3 (2020)", "C4 (2024)", "C5 (2028, proj.)"],
                gridcolor="rgba(255,255,255,0.04)", color="#64748b",
            ),
            height=300,
            margin=dict(l=10, r=80, t=16, b=10),
            legend=dict(orientation="h", y=1.06, font=dict(size=10, color="#94a3b8")),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
        )
        st.plotly_chart(_fig_mult, use_container_width=True)

        # ── Left bottom: ratio trend chart ────────────────────────────────────
        # Shows r[i] = multiple[i]/multiple[i-1], which is rising toward 1.0
        _ratio_x     = list(range(3, 3 + len(_ratios)))   # [3, 4] for C3, C4
        _ratio_x_lbl = [f"C{n}" for n in _ratio_x]

        _fig_rat = go.Figure()

        # Reference line at 1.0
        _fig_rat.add_hline(y=1.0, line=dict(color="#334155", width=1, dash="dot"))
        _fig_rat.add_annotation(x=_ratio_x[-1]+0.3, y=1.0, text="1.0 = no decay",
            showarrow=False, font=dict(size=9, color="#475569"))

        _fig_rat.add_trace(go.Scatter(
            x=_ratio_x, y=_ratios,
            mode="markers+lines+text",
            marker=dict(size=12, color=C_BLUE, line=dict(color="white", width=1.5)),
            line=dict(color=C_BLUE, width=1.5),
            text=[f"{r:.3f}" for r in _ratios],
            textposition="top center",
            textfont=dict(color="#e2e8f0", size=10),
            name="Observed ratio",
        ))

        # Projected ratios at C5
        _fig_rat.add_trace(go.Scatter(
            x=[5, 5], y=[_r_pess, _r_opt],
            mode="markers",
            marker=dict(size=10, color=C_AMBER, symbol="line-ew-open"),
            showlegend=False,
        ))
        _fig_rat.add_shape(type="line",
            x0=5, x1=5, y0=_r_pess, y1=_r_opt,
            line=dict(color=C_AMBER, width=3))
        _fig_rat.add_trace(go.Scatter(
            x=[5], y=[_r_cent],
            mode="markers+text",
            marker=dict(size=12, color=C_AMBER, symbol="diamond",
                        line=dict(color="white", width=1.5)),
            text=[f"{_r_cent:.3f}"], textposition="middle right",
            textfont=dict(color=C_AMBER, size=10),
            name=f"C5 projected {_r_cent:.3f}",
        ))

        _fig_rat.update_layout(
            yaxis_title="Ratio (this multiple / previous)",
            yaxis=dict(range=[0, 1.1], gridcolor="rgba(255,255,255,0.04)", color="#64748b"),
            xaxis=dict(
                tickvals=_ratio_x + [5],
                ticktext=_ratio_x_lbl + ["C5 (proj.)"],
                gridcolor="rgba(255,255,255,0.04)", color="#64748b",
            ),
            height=220,
            margin=dict(l=10, r=80, t=10, b=10),
            legend=dict(orientation="h", y=1.06, font=dict(size=10, color="#94a3b8")),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
        )
        st.plotly_chart(_fig_rat, use_container_width=True)

        st.caption(
            f"Top chart: historical multiples + C5 projection band. "
            f"Bottom chart: ratio = this cycle's multiple ÷ previous cycle's. "
            f"Rising from {_ratios[0]:.3f} → {_ratios[-1]:.3f} means the decay is slowing. "
            f"Convergence factor (observed): {_cf:.3f}."
        )

        # ── Live projection card ──────────────────────────────────────────────
        _pnl_c  = (C_GREEN if _unreal >= 0 else C_RED) if _unreal is not None else C_GRAY
        _unreal_str = f"{_unreal:+.1%}" if _unreal is not None else "—"
        _ret_str = lambda top: f"{(top/_c5_entry-1):+.0%} · " if _c5_entry else ""
        st.markdown(
            f'<div class="glass" style="margin-top:8px">'
            f'<div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:.1em;'
            f'color:#475569;margin-bottom:10px">Cycle 5 — Live  '
            f'<span style="font-weight:400;color:#334155">{_c5_bot_lbl}</span></div>'
            f'<div style="display:flex;gap:28px;flex-wrap:wrap">'
            f'  <div><div style="font-size:0.7rem;color:#64748b">vs entry</div>'
            f'    <div style="font-size:1.15rem;font-weight:700;color:{_pnl_c}">{_unreal_str}</div>'
            f'    <div style="font-size:0.68rem;color:#475569">${_cur:,.0f} now</div></div>'
            f'  <div><div style="font-size:0.7rem;color:#64748b">Pessimistic ({_m_pess:.1f}×)</div>'
            f'    <div style="font-size:1.15rem;font-weight:700;color:#e2e8f0">${_top_pess:,.0f}</div>'
            f'    <div style="font-size:0.68rem;color:#64748b">'
            f'    {_ret_str(_top_pess)}{(_top_pess/_cur-1):+.0%} remaining</div></div>'
            f'  <div><div style="font-size:0.7rem;color:{C_AMBER}">Central ({_m_cent:.1f}×)</div>'
            f'    <div style="font-size:1.15rem;font-weight:700;color:{C_AMBER}">${_top_cent:,.0f}</div>'
            f'    <div style="font-size:0.68rem;color:#64748b">'
            f'    {_ret_str(_top_cent)}{(_top_cent/_cur-1):+.0%} remaining</div></div>'
            f'  <div><div style="font-size:0.7rem;color:{C_TEAL}">Optimistic ({_m_opt:.1f}×)</div>'
            f'    <div style="font-size:1.15rem;font-weight:700;color:{C_TEAL}">${_top_opt:,.0f}</div>'
            f'    <div style="font-size:0.68rem;color:#64748b">'
            f'    {_ret_str(_top_opt)}{(_top_opt/_cur-1):+.0%} remaining</div></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with amp_right:
        # ── Historical multiples table ────────────────────────────────────────
        st.markdown(
            '<div style="font-size:0.72rem;font-weight:700;color:#94a3b8;margin-bottom:4px">Historical multiples</div>'
            '<div style="font-size:0.66rem;color:#334155;margin-bottom:6px">'
            'All values from engine walk-forward detection</div>',
            unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Cycle": f"C{c['cycle_num']} ({str(c['top_date'])[:4]})",
             "Bottom": f"${c['bottom']:,.0f}",
             "Top":    f"${c['top']:,.0f}",
             "Multiple": f"{c['multiple']:.1f}×"}
            for c in _hist_cycles
        ]), use_container_width=True, hide_index=True)

        # ── Ratio table ───────────────────────────────────────────────────────
        st.markdown(
            '<div style="font-size:0.72rem;font-weight:700;color:#94a3b8;margin-top:14px;margin-bottom:6px">'
            'Consecutive ratios (this ÷ previous)</div>',
            unsafe_allow_html=True)
        _rtbl = []
        for i, r in enumerate(_ratios):
            cn = _cnums[i+1]
            _rtbl.append({"Cycle": f"C{cn}", "Ratio": f"{r:.3f}",
                           "Distance to 1.0": f"{1-r:.3f}"})
        _rtbl.append({"Cycle": "C5 pess.", "Ratio": f"{_r_pess:.3f}",
                       "Distance to 1.0": f"{_d_pess:.3f}"})
        _rtbl.append({"Cycle": "C5 central", "Ratio": f"{_r_cent:.3f}",
                       "Distance to 1.0": f"{_d_cent:.3f}"})
        _rtbl.append({"Cycle": "C5 opt.", "Ratio": f"{_r_opt:.3f}",
                       "Distance to 1.0": f"{_d_opt:.3f}"})
        st.dataframe(pd.DataFrame(_rtbl), use_container_width=True, hide_index=True)

        # ── C5 scenario table ─────────────────────────────────────────────────
        st.markdown(
            '<div style="font-size:0.72rem;font-weight:700;color:#94a3b8;margin-top:14px;margin-bottom:6px">'
            'C5 projection scenarios</div>',
            unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Scenario": "Pessimistic", "Multiple": f"{_m_pess:.1f}×",
             "Top": f"${_top_pess:,.0f}", "vs prev. top": f"{_top_pess/_prev_top-1:+.0%}"},
            {"Scenario": "Central",     "Multiple": f"{_m_cent:.1f}×",
             "Top": f"${_top_cent:,.0f}", "vs prev. top": f"{_top_cent/_prev_top-1:+.0%}"},
            {"Scenario": "Optimistic",  "Multiple": f"{_m_opt:.1f}×",
             "Top": f"${_top_opt:,.0f}",  "vs prev. top": f"{_top_opt/_prev_top-1:+.0%}"},
        ]), use_container_width=True, hide_index=True)

        st.caption(
            f"Pessimistic: ratio stays at {_r_pess:.3f} (decay unchanged). "
            f"Central: convergence continues at observed rate (×{_cf:.3f} per cycle). "
            f"Optimistic: convergence accelerates. "
            f"All anchored to C5 bottom {_c5_bot_lbl}."
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Cycle comparison ──────────────────────────────────────────────────────
    st.markdown('<div class="section-head">Cycle Comparison</div>', unsafe_allow_html=True)
    st.caption("Price indexed to 100 at anchor. Toggle cycles via the legend. Hover for date and price.")
    cmp_opts = cmp_controls(cycle_tops)
    cmp_fig = build_cmp_chart(btc, cy,
                              max_days=cmp_opts["cmp_days"],
                              show_band=cmp_opts["cmp_band"],
                              align_to=cmp_opts["cmp_anchor"],
                              selected=cmp_opts["cmp_sel"],
                              cycle_tops=cycle_tops)
    st.plotly_chart(cmp_fig, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Date explorer ─────────────────────────────────────────────────────────
    date_explorer(btc, opp_e, conf_e, frag_e, env_e, euph_e, cyc_e, history=history)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-size:0.68rem;color:#334155;text-align:center">'
        f'BDE v6  ·  {len(history["signals"])} signals through {history["data_through"]}'
        f'  ·  Not financial advice.'
        f'</div>',
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
