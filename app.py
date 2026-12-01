"""
S&P 500 sentiment board.

Every 15 minutes this server:
  1. loads the S&P 500 constituents,
  2. pulls recent prices from Yahoo Finance (yfinance) and scores price momentum,
  3. pulls recent Yahoo Finance headlines per stock and scores them with VADER,
  4. blends both into a score from -100 (most bearish) to +100 (most bullish),
  5. serves the 10 highest (long) and 10 lowest (short) scores at /api/sentiment.
"""
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO

import pandas as pd
import requests
import yfinance as yf
from flask import Flask, jsonify, send_from_directory
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

REFRESH_SECONDS = 15 * 60
NEWS_WORKERS = 8            # parallel Yahoo news requests
NEWS_HALF_LIFE_HOURS = 24   # older headlines count for less
W_NEWS, W_MOMENTUM = 0.6, 0.4
TOP_N = 10
BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE, "sp500_cache.json")

app = Flask(__name__, static_folder="static")
analyzer = SentimentIntensityAnalyzer()
lock = threading.Lock()
state = {"status": "loading", "stage": "Starting up", "partial": False, "updated_at": None, "next_update": None,
         "long": [], "short": [], "market": None, "universe": 0, "with_news": 0, "error": None}


def log(*a):
    print(*a, flush=True)


def set_stage(text):
    with lock:
        state["stage"] = text
    log("Stage:", text)


# ---------- universe ----------
def load_universe():
    """Return {yahoo_ticker: company_name} for the S&P 500."""
    try:
        r = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0 (sentiment-board)"}, timeout=20)
        r.raise_for_status()
        df = pd.read_html(StringIO(r.text))[0]
        out = {s.replace(".", "-"): n for s, n in zip(df["Symbol"], df["Security"])}
        with open(CACHE_FILE, "w") as f:
            json.dump(out, f)
        return out
    except Exception as e:
        log("Universe download failed, using cache:", e)
        with open(CACHE_FILE) as f:
            return json.load(f)


# ---------- momentum ----------
def momentum_scores(tickers):
    """Return {ticker: dict(price, r1, r5, r20, mom)} using daily closes (downloaded in chunks)."""
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        set_stage(f"Downloading prices ({min(i + 100, len(tickers))}/{len(tickers)})")
        try:
            data = yf.download(chunk, period="3mo", interval="1d", group_by="ticker",
                               auto_adjust=True, threads=True, progress=False, timeout=30)
        except Exception as e:
            log("Price chunk failed:", e)
            continue
        for t in chunk:
            try:
                close = data[t]["Close"].dropna()
                if len(close) < 21:
                    continue
                p = float(close.iloc[-1])
                r1 = p / float(close.iloc[-2]) - 1
                r5 = p / float(close.iloc[-6]) - 1
                r20 = p / float(close.iloc[-21]) - 1
                raw = 0.5 * (r1 / 0.03) + 0.3 * (r5 / 0.06) + 0.2 * (r20 / 0.12)
                out[t] = {"price": p, "r1": r1, "r5": r5, "r20": r20, "mom": math.tanh(raw)}
            except Exception:
                continue
    log(f"Prices ready for {len(out)} of {len(tickers)} stocks")
    return out


# ---------- market (S&P 500 index) ----------
def market_summary():
    """S&P 500 index level, day change, 5-day return and ~3 months of closes."""
    try:
        data = yf.download("^GSPC", period="6mo", interval="1d", auto_adjust=True, progress=False)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna().tail(66)
        if len(close) < 6:
            return None
        last, prev = float(close.iloc[-1]), float(close.iloc[-2])
        return {
            "level": round(last, 2),
            "change": round(last - prev, 2),
            "change_pct": round((last / prev - 1) * 100, 2),
            "r5": float(last / float(close.iloc[-6]) - 1),
            "period_change_pct": round((last / float(close.iloc[0]) - 1) * 100, 2),
            "high": round(float(close.max()), 2),
            "low": round(float(close.min()), 2),
            "as_of": close.index[-1].strftime("%Y-%m-%d"),
            "dates": [d.strftime("%Y-%m-%d") for d in close.index],
            "closes": [round(float(v), 2) for v in close],
        }
    except Exception as e:
        log("Market summary failed:", e)
        return None


# ---------- news ----------
def _parse_item(item):
    c = item.get("content") or item
    title = c.get("title") or ""
    summary = c.get("summary") or c.get("description") or ""
    ts = None
    if c.get("pubDate"):
        try:
            ts = datetime.fromisoformat(c["pubDate"].replace("Z", "+00:00")).timestamp()
        except Exception:
            pass
    if ts is None and item.get("providerPublishTime"):
        ts = float(item["providerPublishTime"])
    return title, summary, ts


news_errors = []


def news_score(ticker):
    """Recency-weighted VADER score of recent headlines, in [-1, 1]."""
    try:
        items = yf.Ticker(ticker).news or []
    except Exception as e:
        news_errors.append(repr(e))
        return None
    now = time.time()
    num = den = 0.0
    heads = []
    for it in items:
        title, summary, ts = _parse_item(it)
        if not title:
            continue
        s = analyzer.polarity_scores(f"{title}. {summary}")["compound"]
        age_h = max(0.0, (now - ts) / 3600) if ts else 48.0
        w = 0.5 ** (age_h / NEWS_HALF_LIFE_HOURS)
        num += w * s
        den += w
        heads.append((w, s, title))
    if not heads:
        return None
    heads.sort(reverse=True)
    return {"score": num / den if den else 0.0, "count": len(heads),
            "headline": heads[0][2], "headline_score": heads[0][1]}


# ---------- refresh ----------
def build_rows(tickers, universe, mom, news, mkt_r5):
    rows = []
    for t in tickers:
        m = mom.get(t)
        if not m:
            continue
        n = news.get(t)
        if n:
            composite = W_NEWS * n["score"] + W_MOMENTUM * m["mom"]
        else:                       # no headlines: lower conviction
            composite = 0.5 * W_MOMENTUM * m["mom"]
        rows.append({
            "ticker": t, "name": universe[t], "score": round(composite * 100, 1),
            "price": round(m["price"], 2), "r1": round(m["r1"] * 100, 2),
            "r5": round(m["r5"] * 100, 2),
            "rel5": round((m["r5"] - mkt_r5) * 100, 2) if mkt_r5 is not None else None,
            "news_score": round(n["score"] * 100, 1) if n else None,
            "news_count": n["count"] if n else 0,
            "headline": n["headline"] if n else None,
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def publish(rows, market, partial):
    now = time.time()
    with lock:
        state.update(
            status="ok", error=None, partial=partial, universe=len(rows), market=market,
            with_news=sum(1 for r in rows if r["news_count"]),
            long=rows[:TOP_N], short=list(reversed(rows[-TOP_N:])),
            updated_at=datetime.fromtimestamp(now, timezone.utc).isoformat())
        if not partial:
            state["stage"] = "Idle"
            state["next_update"] = datetime.fromtimestamp(
                now + REFRESH_SECONDS, timezone.utc).isoformat()


def refresh():
    set_stage("Loading the S&P 500 list")
    universe = load_universe()
    tickers = list(universe)
    mom = momentum_scores(tickers)
    if not mom:
        raise RuntimeError("Yahoo Finance returned no price data (possibly rate-limited)")
    set_stage("Downloading S&P 500 index")
    market = market_summary()
    mkt_r5 = market["r5"] if market else None

    # First run: show momentum-only results right away so the page isn't empty.
    with lock:
        first_run = state["status"] != "ok"
    if first_run:
        publish(build_rows(tickers, universe, mom, {}, mkt_r5), market, partial=True)

    n_total = len(tickers)
    done = [0]

    def work(t):
        r = news_score(t)
        done[0] += 1
        if done[0] % 25 == 0:
            set_stage(f"Reading headlines ({done[0]}/{n_total})")
        return r

    news_errors.clear()
    set_stage(f"Reading headlines (0/{n_total})")
    with ThreadPoolExecutor(NEWS_WORKERS) as ex:
        news = dict(zip(tickers, ex.map(work, tickers)))
    got = sum(1 for v in news.values() if v)
    log(f"Headlines found for {got} of {n_total} stocks; {len(news_errors)} request errors. First: {news_errors[:1]}")
    publish(build_rows(tickers, universe, mom, news, mkt_r5), market, partial=False)


def loop():
    while True:
        started = time.time()
        try:
            refresh()
            log("Refreshed", datetime.now().isoformat(timespec="seconds"))
        except Exception as e:
            log("Refresh failed:", repr(e))
            with lock:
                state["error"] = str(e)
                if state["status"] == "loading":
                    state["status"] = "error"
                state["next_update"] = datetime.fromtimestamp(
                    time.time() + 60, timezone.utc).isoformat()
            time.sleep(60)
            continue
        time.sleep(max(5, REFRESH_SECONDS - (time.time() - started)))


@app.route("/api/sentiment")
def api():
    with lock:
        return jsonify(state)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


_started_pid = None
_start_lock = threading.Lock()


def ensure_started():
    """Start the refresh thread in THIS process. Gunicorn can import the app in its
    master process and then fork workers, and threads do not survive a fork."""
    global _started_pid
    pid = os.getpid()
    if _started_pid == pid:
        return
    with _start_lock:
        if _started_pid != pid:
            _started_pid = pid
            threading.Thread(target=loop, daemon=True).start()
            log("Refresh thread started in process", pid)


@app.before_request
def _kick_refresh():
    ensure_started()


if __name__ == "__main__":
    ensure_started()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
