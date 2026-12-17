from datetime import date
from urllib.parse import quote
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = "https://api.upstox.com"

def style():
    st.markdown("""<style>
    .block-container{padding-top:2rem;max-width:1400px}
    [data-testid="stMetric"]{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:14px 18px;
      background:linear-gradient(135deg,rgba(37,99,235,.12),rgba(16,185,129,.08))}
    .stTabs [data-baseweb="tab"]{font-weight:600;padding:8px 14px}
    </style>""", unsafe_allow_html=True)

def _chart(fig, title, height=380):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h"), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

def render_trends(history, period):
    st.subheader("Market trends")
    names = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "SENSEX": "^BSESN"}
    frames = {n: history(s, period, "1d") for n, s in names.items()}
    fig = go.Figure()
    for n, d in frames.items():
        if not d.empty:
            fig.add_scatter(x=d.index, y=d["Close"] / d["Close"].iloc[0] * 100, name=n)
    _chart(fig, "Relative performance (start = 100)")
    pick = st.selectbox("Trend chart", list(names))
    d = frames[pick]
    if d.empty:
        st.warning("No data returned.")
        return
    fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name=pick))
    for n in (20, 50):
        fig.add_scatter(x=d.index, y=d["Close"].ewm(span=n, adjust=False).mean(), name=f"EMA {n}")
    _chart(fig, f"{pick} daily trend", 480)

@st.cache_data(ttl=30, show_spinner=False)
def _get(path, token, params=None):
    r = requests.get(API + path, params=params, timeout=15,
                     headers={"Accept": "application/json", "Authorization": f"Bearer {token}"})
    r.raise_for_status()
    return r.json()["data"]

def render_fo():
    st.subheader("F&O script in focus: NIFTY")
    try:
        token = st.secrets["UPSTOX_TOKEN"]
    except Exception:
        st.info("Add UPSTOX_TOKEN under app Settings → Secrets to load live F&O data.")
        return
    a, b, c = st.columns(3)
    strike = a.number_input("Strike", value=26300, step=50)
    expiry = b.date_input("Expiry", value=date(2026, 12, 22))
    if c.button("Refresh data"):
        _get.clear()
    try:
        chain = _get("/v2/option/chain", token,
                     {"instrument_key": "NSE_INDEX|Nifty 50", "expiry_date": expiry.isoformat()})
    except Exception as e:
        st.error(f"Upstox request failed: {e}")
        return
    rows = {int(x["strike_price"]): x for x in chain or []}
    if strike not in rows:
        st.warning("No data for this strike and expiry.")
        return
    row = rows[strike]
    spot = row.get("underlying_spot_price") or 0
    x, y, z = st.columns(3)
    x.metric("NIFTY spot", f"{spot:,.2f}")
    y.metric("Distance to strike", f"{strike - spot:+,.0f} pts")
    z.metric("Strike PCR", f"{row.get('pcr') or 0:.2f}")

    sides = {"CE": row.get("call_options") or {}, "PE": row.get("put_options") or {}}
    for col, (side, opt) in zip(st.columns(2), sides.items()):
        m, g = opt.get("market_data") or {}, opt.get("option_greeks") or {}
        ltp, prev = m.get("ltp") or 0, m.get("close_price") or 0
        with col:
            st.metric(f"{strike} {side} premium", f"₹{ltp:,.2f}", f"{ltp - prev:+,.2f}" if prev else None)
            st.table(pd.DataFrame({"Value": {
                "Bid / Ask": f"{m.get('bid_price', 0)} / {m.get('ask_price', 0)}",
                "OI": f"{m.get('oi', 0):,.0f}",
                "Change in OI": f"{(m.get('oi') or 0) - (m.get('prev_oi') or 0):+,.0f}",
                "Volume": f"{m.get('volume', 0):,.0f}",
                "IV": f"{g.get('iv', 0):.2f}",
                "Delta": f"{g.get('delta', 0):.3f}",
                "Theta": f"{g.get('theta', 0):.2f}"}}))

    near = [k for k in sorted(rows) if abs(k - strike) <= 500]
    def md(k, leg):
        return (rows[k].get(leg) or {}).get("market_data") or {}
    for title, fn in (("Open interest by strike", lambda m: m.get("oi") or 0),
                      ("Change in OI", lambda m: (m.get("oi") or 0) - (m.get("prev_oi") or 0))):
        fig = go.Figure()
        for leg, name, color in (("call_options", "Call", "#ef4444"), ("put_options", "Put", "#10b981")):
            fig.add_bar(x=near, y=[fn(md(k, leg)) for k in near], name=name, marker_color=color)
        fig.add_vline(x=strike, line_dash="dot")
        _chart(fig, title)

    side = st.radio("Premium chart and payoff", ["CE", "PE"], horizontal=True)
    opt = sides[side]
    try:
        key = quote(opt["instrument_key"], safe="")
        candles = _get(f"/v3/historical-candle/intraday/{key}/minutes/5", token)["candles"]
        d = pd.DataFrame([r[:5] for r in candles], columns=["t", "o", "h", "l", "c"])
        d["t"] = pd.to_datetime(d["t"])
        d = d.sort_values("t")
        _chart(go.Figure(go.Candlestick(x=d.t, open=d.o, high=d.h, low=d.l, close=d.c)),
               f"{strike} {side}: today, 5-minute")
    except Exception:
        st.caption("No intraday candles available right now.")
    premium = (opt.get("market_data") or {}).get("ltp") or 0
    levels = list(range(int(strike) - 800, int(strike) + 801, 50))
    sign = 1 if side == "CE" else -1
    pay = [max(sign * (s - strike), 0) - premium for s in levels]
    fig = go.Figure(go.Scatter(x=levels, y=pay, fill="tozeroy", name="P/L per unit"))
    fig.add_hline(y=0)
    _chart(fig, f"Buy {strike} {side} at ₹{premium:,.2f}: P/L at expiry per unit, before charges")
