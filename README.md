# S&P 500 sentiment board

Scores every S&P 500 stock from Yahoo Finance data and shows the top 10 long and top 10 short, refreshed every 15 minutes.

## Run it

    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Open http://localhost:5000. The first scan takes a few minutes; after that the lists refresh every 15 minutes and the page polls for new results.

The page also shows an S&P 500 index banner (latest close, day change, 3-month chart) and each stock's 5-day return relative to the index.

## How the score works

- Headline tone: VADER sentiment on each recent Yahoo Finance story, weighted so newer stories count more (24h half-life).
- Momentum: 1, 5 and 20 day price returns, squashed into -1..1.
- Score = 60% headline tone + 40% momentum, scaled to -100..+100. No news means half the momentum weight only.

Tweak `REFRESH_SECONDS`, `W_NEWS`, `W_MOMENTUM` and `NEWS_WORKERS` at the top of `app.py`.

## Notes

- Yahoo has no official public API. yfinance uses unofficial endpoints, so Yahoo may rate-limit or change them. If scans start failing, upgrade with `pip install -U yfinance`.
- To host publicly: `pip install gunicorn`, then `gunicorn -w 1 -b 0.0.0.0:8000 app:app` (keep one worker so there is one refresh thread).
- Not investment advice.
