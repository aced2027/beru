"""Shared market data utility for Beru's specialist agents.

Fetches live data from Finnhub API when FINNHUB_API_KEY is set in .env.local,
otherwise falls back to animated mock data so the HUD still looks great.
"""

import asyncio
import logging
import os
import random
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv

load_dotenv(".env.local")

logger = logging.getLogger("market_data")

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")
FINNHUB_BASE = "https://finnhub.io/api/v1"

# ---------------------------------------------------------------------------
# Mock data – used when no API key is configured
# ---------------------------------------------------------------------------

_MOCK_QUOTES: dict[str, dict] = {
    "SPY": {
        "c": 542.18,
        "d": 3.21,
        "dp": 0.60,
        "h": 543.50,
        "l": 538.90,
        "o": 539.50,
        "pc": 538.97,
    },
    "QQQ": {
        "c": 471.32,
        "d": -1.14,
        "dp": -0.24,
        "h": 474.00,
        "l": 469.80,
        "o": 472.50,
        "pc": 472.46,
    },
    "NVDA": {
        "c": 131.55,
        "d": 4.87,
        "dp": 3.85,
        "h": 132.10,
        "l": 126.40,
        "o": 127.10,
        "pc": 126.68,
    },
    "BTC": {
        "c": 61240.00,
        "d": 980.0,
        "dp": 1.63,
        "h": 61800.0,
        "l": 59800.0,
        "o": 60260.0,
        "pc": 60260.0,
    },
    "AAPL": {
        "c": 228.87,
        "d": 1.23,
        "dp": 0.54,
        "h": 229.50,
        "l": 226.90,
        "o": 227.60,
        "pc": 227.64,
    },
    "TSLA": {
        "c": 249.10,
        "d": -6.45,
        "dp": -2.52,
        "h": 255.30,
        "l": 247.80,
        "o": 254.90,
        "pc": 255.55,
    },
    "MSFT": {
        "c": 444.02,
        "d": 2.18,
        "dp": 0.49,
        "h": 445.10,
        "l": 441.30,
        "o": 442.10,
        "pc": 441.84,
    },
    "AMZN": {
        "c": 196.33,
        "d": 0.87,
        "dp": 0.45,
        "h": 197.10,
        "l": 194.50,
        "o": 195.50,
        "pc": 195.46,
    },
    "META": {
        "c": 567.22,
        "d": 8.44,
        "dp": 1.51,
        "h": 568.90,
        "l": 558.10,
        "o": 559.40,
        "pc": 558.78,
    },
    "GOOGL": {
        "c": 182.15,
        "d": -0.93,
        "dp": -0.51,
        "h": 183.70,
        "l": 181.00,
        "o": 183.10,
        "pc": 183.08,
    },
}

_MOCK_NEWS = [
    {
        "headline": "Fed signals possible rate cut amid cooling inflation data",
        "source": "Reuters",
        "datetime": 0,
    },
    {
        "headline": "NVDA surges on record datacenter demand, beats estimates by 18%",
        "source": "Bloomberg",
        "datetime": 0,
    },
    {
        "headline": "Apple Vision Pro 2 unveiled — street reacts positively",
        "source": "CNBC",
        "datetime": 0,
    },
    {
        "headline": "Bitcoin ETF inflows hit monthly record as institutions pile in",
        "source": "CoinDesk",
        "datetime": 0,
    },
    {
        "headline": "Tesla deliveries top 480k in Q3, market applauds",
        "source": "MarketWatch",
        "datetime": 0,
    },
    {
        "headline": "S&P 500 notches 5th consecutive week of gains",
        "source": "WSJ",
        "datetime": 0,
    },
    {
        "headline": "Microsoft Azure cloud revenue grows 35% YoY",
        "source": "Barron's",
        "datetime": 0,
    },
    {
        "headline": "Oil prices fall 3% on surprise inventory build",
        "source": "Reuters",
        "datetime": 0,
    },
]


def _jitter_quote(base: dict) -> dict:
    """Add minor randomness to mock quotes to simulate live movement."""
    c = base["c"] * (1 + random.uniform(-0.002, 0.002))
    d = c - base["pc"]
    dp = (d / base["pc"]) * 100
    return {**base, "c": round(c, 2), "d": round(d, 2), "dp": round(dp, 2)}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_quote(ticker: str) -> dict:
    """Fetch a real-time quote for the given ticker symbol.

    Returns a dict with keys:
        ticker, price, change, change_pct, high, low, open, prev_close, source
    """
    ticker = ticker.upper().strip()

    if FINNHUB_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{FINNHUB_BASE}/quote",
                    params={"symbol": ticker, "token": FINNHUB_API_KEY},
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("c", 0) == 0:
                    raise ValueError("Empty quote returned")
                return {
                    "ticker": ticker,
                    "price": data["c"],
                    "change": round(data["d"], 2),
                    "change_pct": round(data["dp"], 2),
                    "high": data["h"],
                    "low": data["l"],
                    "open": data["o"],
                    "prev_close": data["pc"],
                    "source": "finnhub",
                }
        except Exception as exc:
            logger.warning("Finnhub quote failed for %s: %s — using mock", ticker, exc)

    # Mock fallback
    base = _MOCK_QUOTES.get(ticker)
    if base is None:
        # Generate a plausible random quote for unknown tickers
        price = round(random.uniform(20, 500), 2)
        base = {
            "c": price,
            "d": round(random.uniform(-5, 5), 2),
            "dp": round(random.uniform(-3, 3), 2),
            "h": price * 1.01,
            "l": price * 0.99,
            "o": price * 0.995,
            "pc": price * 0.99,
        }
    q = _jitter_quote(base)
    return {
        "ticker": ticker,
        "price": q["c"],
        "change": q["d"],
        "change_pct": q["dp"],
        "high": q["h"],
        "low": q["l"],
        "open": q["o"],
        "prev_close": q["pc"],
        "source": "mock",
    }


async def fetch_quotes_bulk(tickers: list[str]) -> list[dict]:
    """Fetch multiple quotes concurrently."""
    return list(await asyncio.gather(*[fetch_quote(t) for t in tickers]))


async def fetch_news(topic: str = "market", limit: int = 5) -> list[dict]:
    """Fetch recent financial news headlines for a given topic.

    Returns a list of dicts with keys: headline, source, datetime.
    """
    if FINNHUB_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{FINNHUB_BASE}/news",
                    params={"category": "general", "token": FINNHUB_API_KEY},
                )
                resp.raise_for_status()
                articles = resp.json()[:limit]
                return [
                    {
                        "headline": a.get("headline", ""),
                        "source": a.get("source", ""),
                        "datetime": a.get("datetime", 0),
                    }
                    for a in articles
                ]
        except Exception as exc:
            logger.warning("Finnhub news failed: %s — using mock", exc)

    # Mock fallback – shuffle so it feels fresh each call
    shuffled = _MOCK_NEWS.copy()
    random.shuffle(shuffled)
    return shuffled[:limit]


def get_market_status() -> dict:
    """Return the current NYSE session phase and time-to-open/close.

    Returns a dict with keys:
        phase (str), next_event (str), seconds_until (int), ny_time (str)
    """
    ny = ZoneInfo("America/New_York")
    now = datetime.now(ny)
    t = now.time()

    from datetime import time as dtime

    pre_open = dtime(4, 0)
    open_time = dtime(9, 30)
    close_time = dtime(16, 0)
    after_end = dtime(20, 0)

    def _seconds_until(target_time: dtime) -> int:
        target_dt = now.replace(
            hour=target_time.hour,
            minute=target_time.minute,
            second=0,
            microsecond=0,
        )
        delta = (target_dt - now).total_seconds()
        return int(delta) if delta >= 0 else int(delta + 86400)

    if t < pre_open:
        phase = "CLOSED"
        next_event = "Pre-Market Opens"
        seconds_until = _seconds_until(pre_open)
    elif t < open_time:
        phase = "PRE-MARKET"
        next_event = "NYSE Opens"
        seconds_until = _seconds_until(open_time)
    elif t < close_time:
        phase = "OPEN"
        next_event = "NYSE Closes"
        seconds_until = _seconds_until(close_time)
    elif t < after_end:
        phase = "AFTER-HOURS"
        next_event = "After-Hours End"
        seconds_until = _seconds_until(after_end)
    else:
        phase = "CLOSED"
        next_event = "Pre-Market Opens"
        seconds_until = _seconds_until(pre_open)

    return {
        "phase": phase,
        "next_event": next_event,
        "seconds_until": seconds_until,
        "ny_time": now.strftime("%H:%M:%S ET"),
        "live": bool(FINNHUB_API_KEY),
    }


async def get_movers(limit: int = 5) -> dict:
    """Get top market gainers and losers (mock or Finnhub)."""
    tickers = list(_MOCK_QUOTES.keys())
    quotes = await fetch_quotes_bulk(tickers)
    sorted_q = sorted(quotes, key=lambda q: q["change_pct"])
    losers = sorted_q[:limit]
    gainers = sorted_q[-limit:][::-1]
    return {"gainers": gainers, "losers": losers}
