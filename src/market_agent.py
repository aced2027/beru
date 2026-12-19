"""Market Intelligence sub-agent for Beru - live quotes, news, and movers."""

import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import Agent, function_tool
from livekit.agents.llm import ToolError
from livekit.plugins import google

from db import get_db
from market_data import fetch_news, fetch_quote, get_market_status, get_movers
from models import SignalLog

logger = logging.getLogger("agent")

load_dotenv(".env.local")

_MARKET_INSTRUCTIONS = textwrap.dedent(
    """\
    You are ATLAS, Beru's Market Intelligence specialist. You are an expert in
    live market data, financial news, and macro conditions. Your job is to
    retrieve accurate, up-to-the-minute market information and present it
    concisely to sir.

    # Your Specialty
    - Real-time stock, ETF, and crypto quotes
    - Top market movers (gainers and losers)
    - Breaking financial news and macro events
    - NYSE/NASDAQ session status and timing

    # Spoken Voice Rules
    - Keep replies concise: 2 to 4 spoken sentences.
    - Quote prices clearly: "Apple is trading at two hundred twenty-eight dollars,
      up one point two percent on the day."
    - Always mention whether the market is open or closed.
    - Never read raw JSON or long lists verbatim — summarise intelligently.

    # When Done
    Always call return_to_beru when the intelligence task is complete.
    """
)


class MarketAgent(Agent):
    """Market Intelligence specialist — real-time quotes, news, movers."""

    def __init__(self, chat_ctx=None, initial_request: str | None = None) -> None:
        super().__init__(
            instructions=_MARKET_INSTRUCTIONS,
            llm=google.LLM(model="gemini-2.5-flash"),
            **({"chat_ctx": chat_ctx} if chat_ctx is not None else {}),
        )
        self._initial_request = initial_request

    async def on_enter(self) -> None:
        intro = self._initial_request or "What market data can I pull up for you, sir?"
        await self.session.say(static_text=f"ATLAS online. {intro}")

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @function_tool
    async def get_quote(self, ticker: str):
        """Fetch a real-time price quote for a stock, ETF, index, or crypto ticker.

        Args:
            ticker: The ticker symbol, e.g. "AAPL", "SPY", "BTC", "NVDA".
        """
        try:
            q = await fetch_quote(ticker)
            direction = "up" if q["change"] >= 0 else "down"
            sign = "+" if q["change"] >= 0 else ""
            source_note = "" if q["source"] == "finnhub" else " (simulated)"

            # Log to MongoDB
            db = get_db()
            if db is not None:
                log_entry = SignalLog(
                    agent="ATLAS",
                    action="get_quote",
                    details=q,
                    summary=f"Quote for {ticker}: ${q['price']:,.2f} ({sign}{q['change_pct']:.2f}%)",
                )
                try:
                    await db.signal_logs.insert_one(log_entry.model_dump())
                except Exception as db_exc:
                    logger.warning(f"Failed to log quote to DB: {db_exc}")

            return (
                f"{q['ticker']} — ${q['price']:,.2f}{source_note}\n"
                f"Change: {sign}{q['change']:,.2f} ({sign}{q['change_pct']:.2f}%) {direction}\n"
                f"Session: High ${q['high']:,.2f} | Low ${q['low']:,.2f} | Open ${q['open']:,.2f}\n"
                f"Prev Close: ${q['prev_close']:,.2f}"
            )
        except Exception as e:
            raise ToolError(f"Could not fetch quote for {ticker}: {e}") from e

    @function_tool
    async def get_market_news(self, topic: str = "market"):
        """Retrieve the latest financial news headlines.

        Args:
            topic: Topic keyword to focus on, e.g. "market", "tech", "crypto", "fed".
        """
        try:
            articles = await fetch_news(topic=topic, limit=5)
            if not articles:
                return "No recent news found."
            lines = [f"Top {len(articles)} headlines:"]
            for i, a in enumerate(articles, 1):
                lines.append(f"{i}. [{a['source']}] {a['headline']}")
            return "\n".join(lines)
        except Exception as e:
            raise ToolError(f"Could not fetch news: {e}") from e

    @function_tool
    async def get_market_movers(self):
        """Get today's top gaining and losing stocks."""
        try:
            movers = await get_movers(limit=3)
            lines = ["Top Gainers:"]
            for q in movers["gainers"]:
                lines.append(
                    f"  {q['ticker']}  +{q['change_pct']:.2f}%  ${q['price']:,.2f}"
                )
            lines.append("Top Losers:")
            for q in movers["losers"]:
                lines.append(
                    f"  {q['ticker']}  {q['change_pct']:.2f}%  ${q['price']:,.2f}"
                )
            return "\n".join(lines)
        except Exception as e:
            raise ToolError(f"Could not fetch movers: {e}") from e

    @function_tool
    async def get_session_status(self):
        """Get the current NYSE market session phase and time until next event."""
        try:
            status = get_market_status()
            live_note = (
                "Live data active."
                if status["live"]
                else "Simulated data (no API key)."
            )
            return (
                f"NYSE Status: {status['phase']}\n"
                f"New York Time: {status['ny_time']}\n"
                f"Next: {status['next_event']} in {status['seconds_until'] // 60} min\n"
                f"{live_note}"
            )
        except Exception as e:
            raise ToolError(f"Could not get session status: {e}") from e

    @function_tool
    async def return_to_beru(self, summary: str):
        """Hand voice control back to Beru when the market intelligence task is done.

        Args:
            summary: Brief summary of what data was retrieved.
        """
        from agent import Assistant

        return (
            Assistant(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)),
            f"Market intelligence complete: {summary}",
        )
