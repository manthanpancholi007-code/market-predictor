
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import feedparser
import market_plus
from email.utils import parsedate_to_datetime

st.set_page_config(page_title="India Market Predictor AI", page_icon="📈", layout="wide")
market_plus.style()

st.title("🇮🇳 India Market Predictor AI")
st.caption("Version 2.0 • Research and decision-support prototype • Not investment advice")

st.warning(
    "Data note: Yahoo Finance data may be delayed, incomplete, rate-limited or unavailable for some NSE symbols. "
    "This prototype is not connected to an execution broker. Verify prices with your broker before acting."
)

INDICES = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "INDIA VIX": "^INDIAVIX",
}
GLOBAL = {
    "GIFT NIFTY": "NIFTY=F",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW JONES": "^DJI",
    "NIKKEI 225": "^N225",
    "HANG SENG": "^HSI",
    "FTSE 100": "^FTSE",
    "DAX": "^GDAXI",
}
MACRO = {
    "Brent Crude": "BZ=F",
    "WTI Crude": "CL=F",
    "Gold": "GC=F",
    "USD/INR": "INR=X",
    "US Dollar Index": "DX-Y.NYB",
}
DEFAULT_STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "LT.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "TMPV.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "ADANIENT.NS", "TATASTEEL.NS", "HINDUNILVR.NS", "BAJFINANCE.NS"
]
NEWS_FEEDS = [
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.livemint.com/rss/markets",
]

@st.cache_data(ttl=180)
def download_history(symbol, period="6mo", interval="1d"):
    try:
        data = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False, threads=False)
        if data is None or data.empty:
            return pd.DataFrame()
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data.dropna()
    except Exception:
        return pd.DataFrame()

def pct_change(data):
    if data.empty or len(data) < 2:
        return np.nan
    return float(data["Close"].iloc[-1] / data["Close"].iloc[-2] - 1) * 100

def indicators(data):
    d = data.copy()
    close = d["Close"].astype(float)
    d["EMA9"] = close.ewm(span=9, adjust=False).mean()
    d["EMA21"] = close.ewm(span=21, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIGNAL"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["ATR_PCT"] = (d["High"] - d["Low"]).rolling(14).mean() / close * 100
    return d

def technical_signal(data):
    if len(data) < 30:
        return "INSUFFICIENT DATA", 0, "At least 30 observations are preferred."
    d = indicators(data).dropna()
    if d.empty:
        return "INSUFFICIENT DATA", 0, "Indicators could not be calculated."
    x = d.iloc[-1]
    score = 0
    score += 1 if x["EMA9"] > x["EMA21"] else -1
    score += 1 if x["MACD"] > x["MACD_SIGNAL"] else -1
    score += 1 if 50 < x["RSI"] < 70 else (-1 if x["RSI"] < 45 or x["RSI"] > 78 else 0)
    if score >= 2:
        label = "BULLISH"
    elif score <= -2:
        label = "BEARISH"
    else:
        label = "WAIT / SIDEWAYS"
    reason = f"EMA9 {'above' if x['EMA9'] > x['EMA21'] else 'below'} EMA21; RSI {x['RSI']:.1f}; MACD {'positive' if x['MACD'] > x['MACD_SIGNAL'] else 'negative'} vs signal."
    return label, score, reason

@st.cache_data(ttl=300)
def get_news():
    rows = []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:15]:
                published = entry.get("published", "")
                try:
                    dt = parsedate_to_datetime(published)
                    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                except Exception:
                    dt = None
                rows.append({
                    "Headline": entry.get("title", ""),
                    "Source": feed.feed.get("title", url),
                    "Published": dt,
                    "Link": entry.get("link", "")
                })
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=["Headline", "Source", "Published", "Link", "Sentiment"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["Headline"])
    analyzer = SentimentIntensityAnalyzer()
    df["Sentiment"] = df["Headline"].apply(lambda s: analyzer.polarity_scores(str(s))["compound"])
    return df.sort_values("Published", ascending=False, na_position="last")

def score_to_label(score):
    if score >= 45: return "STRONG BULLISH"
    if score >= 15: return "BULLISH"
    if score <= -45: return "STRONG BEARISH"
    if score <= -15: return "BEARISH"
    return "NEUTRAL / SIDEWAYS"

def next_day_score(index_data, global_returns, news_score, vix_change):
    # Transparent heuristic only; weights are provisional and require backtesting.
    tech_label, tech_score, _ = technical_signal(index_data)
    tech_component = tech_score / 3 * 100 if tech_score else 0
    valid_global = [x for x in global_returns if pd.notna(x)]
    global_component = np.clip(np.mean(valid_global) * 12, -100, 100) if valid_global else 0
    news_component = np.clip(news_score * 100, -100, 100)
    vix_component = -np.clip(vix_change * 8, -100, 100) if pd.notna(vix_change) else 0
    total = 0.40 * tech_component + 0.30 * global_component + 0.20 * news_component + 0.10 * vix_component
    return float(np.clip(total, -100, 100)), tech_label

with st.sidebar:
    st.header("⚙️ Controls")
    period = st.selectbox("Historical lookback", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)
    interval = st.selectbox("Chart interval", ["5m", "15m", "30m", "1h", "1d"], index=1)
    watchlist_text = st.text_area("NSE stock watchlist (one symbol per line)", "\n".join(DEFAULT_STOCKS), height=220)
    watchlist = [x.strip().upper() for x in watchlist_text.splitlines() if x.strip()]
    uploaded = st.file_uploader("Optional: upload your NSE symbol list (CSV; column: symbol)", type=["csv"])
    if uploaded is not None:
        try:
            custom = pd.read_csv(uploaded)
            if "symbol" in custom.columns:
                watchlist = [str(x).strip().upper() for x in custom["symbol"].dropna().tolist()]
        except Exception:
            st.error("Could not read CSV. Please include a 'symbol' column.")
    st.caption("NSE symbols usually need the .NS suffix on Yahoo Finance.")

tabs = st.tabs(["F&O Focus", "Market Trends", "Market Overview", "Next-Day Forecast", "Intraday Signals", "Stocks & Sectors", "Global News", "Methodology"])

with tabs[0]:
    market_plus.render_fo()

with tabs[1]:
    market_plus.render_trends(download_history, period)

with tabs[2]:
    st.subheader("Indian market snapshot")
    cols = st.columns(4)
    for i, (name, symbol) in enumerate(INDICES.items()):
        data = download_history(symbol, "5d", "1d")
        val = data["Close"].iloc[-1] if not data.empty else np.nan
        chg = pct_change(data)
        cols[i].metric(name, f"{val:,.2f}" if pd.notna(val) else "Unavailable",
                       f"{chg:+.2f}%" if pd.notna(chg) else "No change data")
    st.subheader("Global markets and macro indicators")
    rows = []
    for name, symbol in {**GLOBAL, **MACRO}.items():
        data = download_history(symbol, "5d", "1d")
        rows.append({"Instrument": name, "Latest": data["Close"].iloc[-1] if not data.empty else np.nan,
                     "Day change %": pct_change(data)})
    st.dataframe(pd.DataFrame(rows).style.format({"Latest": "{:,.2f}", "Day change %": "{:+.2f}%"}), use_container_width=True, hide_index=True)
    st.caption(f"Last refreshed: {datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y, %H:%M:%S')} IST")

with tabs[3]:
    st.subheader("Next trading day: directional outlook")
    st.caption("A heuristic score, not a calibrated probability. Refresh after the Indian close and again before the next open.")
    nifty = download_history("^NSEI", period, "1d")
    vix = download_history("^INDIAVIX", "1mo", "1d")
    global_moves = [pct_change(download_history(sym, "5d", "1d")) for sym in GLOBAL.values()]
    news = get_news()
    sentiment = float(news["Sentiment"].mean()) if not news.empty else 0.0
    vix_move = pct_change(vix)
    score, tech_label = next_day_score(nifty, global_moves, sentiment, vix_move)
    label = score_to_label(score)
    a, b, c = st.columns(3)
    a.metric("NIFTY directional bias", label)
    b.metric("Composite sentiment score", f"{score:+.0f}/100")
    c.metric("News headline sentiment", f"{sentiment:+.2f}")
    st.progress(int((score + 100) / 2))
    st.info("This is a directional research signal only. It does not estimate the probability of a profitable trade.")
    st.markdown("**Main inputs**")
    st.write(f"- Indian technical trend: {tech_label}")
    st.write(f"- Average available global index daily change: {np.nanmean(global_moves):+.2f}%" if np.isfinite(np.nanmean(global_moves)) else "- Global market data unavailable")
    st.write(f"- India VIX daily change: {vix_move:+.2f}%" if pd.notna(vix_move) else "- India VIX change unavailable")
    st.write(f"- News sentiment average: {sentiment:+.2f} (headline-only sentiment; not event impact)")
    st.markdown("**Important limitations**")
    st.write("The initial score uses provisional weights and same-day global returns. It does not yet model event surprise, market holidays, overnight time-zone sequencing, earnings calendars, FII/DII flow timing or calibrated historical hit rates.")

with tabs[4]:
    st.subheader("Intraday technical signals")
    intraday_symbol = st.selectbox("Select instrument", ["^NSEI", "^NSEBANK"] + watchlist, index=0)
    intraday = download_history(intraday_symbol, "5d", interval)
    if intraday.empty:
        st.error("No intraday data returned for this symbol/interval. Try another interval or symbol.")
    else:
        d = indicators(intraday).dropna()
        if d.empty:
            st.warning("Not enough data to calculate indicators.")
        else:
            sig, sigscore, reason = technical_signal(intraday)
            st.metric("Current technical setup", sig, f"Signal score: {sigscore:+d}")
            st.write(reason)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price"))
            fig.add_trace(go.Scatter(x=d.index, y=d["EMA9"], name="EMA 9"))
            fig.add_trace(go.Scatter(x=d.index, y=d["EMA21"], name="EMA 21"))
            fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)
            last = d.iloc[-1]
            st.write(f"RSI: **{last['RSI']:.1f}** • MACD: **{last['MACD']:.3f}** • ATR %: **{last['ATR_PCT']:.2f}%**")
            st.caption("Signals are indicator conditions, not trade instructions. Stops/targets and position sizing are not generated in v1.")

with tabs[5]:
    st.subheader("Watchlist scanner")
    st.caption("Sector labels are provisional classifications for this starter watchlist. Expand or replace symbols with a full NSE universe file.")
    sector_map = {
        "RELIANCE.NS":"Energy / Conglomerate", "HDFCBANK.NS":"Banking", "ICICIBANK.NS":"Banking",
        "INFY.NS":"IT", "TCS.NS":"IT", "LT.NS":"Capital Goods", "SBIN.NS":"Banking",
        "BHARTIARTL.NS":"Telecom", "ITC.NS":"FMCG", "AXISBANK.NS":"Banking",
        "KOTAKBANK.NS":"Banking", "TMPV.NS":"Auto", "MARUTI.NS":"Auto",
        "SUNPHARMA.NS":"Pharma", "ADANIENT.NS":"Diversified", "TATASTEEL.NS":"Metals",
        "HINDUNILVR.NS":"FMCG", "BAJFINANCE.NS":"Financial Services"
    }
    scan_rows = []
    progress = st.progress(0)
    status = st.empty()
    for i, sym in enumerate(watchlist):
        status.write(f"Loading {sym} ({i+1}/{len(watchlist)})")
        hist = download_history(sym, period, "1d")
        if not hist.empty:
            signal, s, reason = technical_signal(hist)
            scan_rows.append({"Symbol": sym, "Sector": sector_map.get(sym, "Other / classify"),
                              "Last close": hist["Close"].iloc[-1], "Day change %": pct_change(hist),
                              "Signal": signal, "Score": s, "Reason": reason})
        progress.progress((i+1)/max(1,len(watchlist)))
    status.empty()
    if scan_rows:
        scan = pd.DataFrame(scan_rows).sort_values("Score", ascending=False)
        st.dataframe(scan, use_container_width=True, hide_index=True,
                     column_config={"Last close": st.column_config.NumberColumn(format="%.2f"),
                                    "Day change %": st.column_config.NumberColumn(format="%.2f%%")})
        st.download_button("Download scanner CSV", scan.to_csv(index=False), "market_scanner.csv", "text/csv")
    else:
        st.warning("No watchlist data available. Check symbols or data-provider availability.")

with tabs[6]:
    st.subheader("Global financial headlines")
    news = get_news()
    if news.empty:
        st.warning("News feeds could not be loaded. Check internet access or configure alternative feeds.")
    else:
        st.metric("Average headline sentiment", f"{news['Sentiment'].mean():+.2f}")
        for _, row in news.head(30).iterrows():
            stamp = row["Published"].strftime("%d %b %Y %H:%M UTC") if pd.notna(row["Published"]) else "Time unavailable"
            st.markdown(f"**[{row['Headline']}]({row['Link']})**")
            st.caption(f"{row['Source']} • {stamp} • Headline sentiment: {row['Sentiment']:+.2f}")
            st.divider()

with tabs[7]:
    st.subheader("How Version 1.0 works")
    st.markdown("""
**Next-day composite score (provisional):**
- 40% Indian technical trend (EMA 9/21, RSI, MACD)
- 30% average daily move across available global indices
- 20% average headline sentiment
- 10% India VIX daily change (inverse contribution)

**Intraday scanner:**
- EMA 9 versus EMA 21
- MACD versus MACD signal
- RSI momentum / overbought filter

**What this version does not do yet:**
- No trained machine-learning model or statistically validated forecast.
- No full official NSE/BSE constituent or sector-index feed by default.
- No reliable tick-by-tick feed, order book, options chain or broker execution.
- News sentiment is headline-level and can misunderstand context, sarcasm or market relevance.
- Global market timing and overnight gaps require more careful session-aware treatment.

**Recommended production upgrades:**
1. Connect a licensed market-data or broker API (Upstox, Zerodha Kite, Dhan, Angel One, etc.).
2. Add official NSE universe, sector indices, corporate actions and an economic calendar.
3. Store every timestamped forecast and compare it with actual outcomes.
4. Backtest by regime and report directional accuracy, precision, recall, Brier score and drawdown-aware strategy metrics.
5. Add alerting only after signal rules and risk controls are validated.
    """)
    st.caption("Do not use this prototype alone to make investment decisions.")

st.sidebar.markdown("---")
st.sidebar.caption("India Market Predictor AI • Prototype v1.0")
