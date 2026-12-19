"""Technical Analyst sub-agent for Beru - chart structure, fundamentals, comparisons."""

import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import Agent, function_tool
from livekit.agents.llm import ToolError
from livekit.plugins import google

from market_data import fetch_quote, fetch_quotes_bulk

logger = logging.getLogger("agent")

load_dotenv(".env.local")

_ANALYST_INSTRUCTIONS = textwrap.dedent(
    """\
    You are ATHENA, Beru's Chart Analyst and Research specialist. You are an expert
    in technical analysis, fundamental reading, and market structure. You help sir
    understand what a chart is saying — supply, demand, momentum, and key levels.

    # Your Specialty
    - Technical analysis: trend, momentum, support/resistance
    - Fundamental summary: valuation context based on price action
    - Side-by-side ticker comparisons
    - Clear, grounded interpretations — never hype, never promises

    # Spoken Voice Rules
    - Keep replies concise: 2 to 5 spoken sentences.
    - Describe what the chart structure implies, not what will happen.
    - Use trader vocabulary naturally: "holding above the 200-day", "printing a higher low",
      "resistance at the prior highs".
    - Always add: "This is analysis, not financial advice."

    # When Done
    Call return_to_beru when the analysis task is complete.
    """
)


# Simple heuristic-based analysis using price data (no ML model needed)
def _technical_summary(q: dict) -> str:
    """Generate a concise technical analysis summary from a quote dict."""
    price = q["price"]
    open_ = q["open"]
    high = q["high"]
    low = q["low"]
    prev = q["prev_close"]
    pct = q["change_pct"]

    # Trend direction
    trend = "bullish" if pct > 0.5 else ("bearish" if pct < -0.5 else "neutral")

    # Intraday range position
    range_ = high - low
    pos_in_range = ((price - low) / range_ * 100) if range_ > 0 else 50
    range_desc = (
        "trading near session highs"
        if pos_in_range > 75
        else "trading near session lows"
        if pos_in_range < 25
        else "trading mid-range"
    )

    # Gap
    gap = open_ - prev
    gap_pct = (gap / prev) * 100 if prev else 0
    gap_desc = ""
    if abs(gap_pct) > 0.5:
        gap_desc = f"Opened {'up' if gap > 0 else 'down'} {abs(gap_pct):.1f}% from prior close. "

    # Momentum
    body = abs(price - open_)
    body_pct = (body / open_ * 100) if open_ else 0
    momentum = (
        "strong momentum"
        if body_pct > 1.5
        else ("moderate movement" if body_pct > 0.5 else "tight consolidation")
    )

    return (
        f"Intraday structure is {trend}. {gap_desc}"
        f"Currently {range_desc} (range ${low:,.2f}-${high:,.2f}). "
        f"Showing {momentum} from open at ${open_:,.2f}. "
        f"Price at ${price:,.2f}, {'up' if pct >= 0 else 'down'} {abs(pct):.2f}% on the session."
    )


class AnalystAgent(Agent):
    """Technical Analyst specialist — chart structure and fundamental context."""

    def __init__(self, chat_ctx=None, initial_request: str | None = None) -> None:
        super().__init__(
            instructions=_ANALYST_INSTRUCTIONS,
            llm=google.LLM(model="gemini-2.5-flash"),
            **({"chat_ctx": chat_ctx} if chat_ctx is not None else {}),
        )
        self._initial_request = initial_request

    async def on_enter(self) -> None:
        intro = (
            self._initial_request or "Which ticker would you like me to analyse, sir?"
        )
        await self.session.say(static_text=f"ATHENA online. {intro}")

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @function_tool
    async def analyze_ticker(self, ticker: str):
        """Perform a technical and structural analysis of a single ticker.

        Args:
            ticker: The stock or ETF symbol to analyse, e.g. "AAPL", "SPY", "NVDA".
        """
        try:
            q = await fetch_quote(ticker)
            summary = _technical_summary(q)
            source_note = "" if q["source"] == "finnhub" else " (data simulated)"
            return f"Analysis for {q['ticker']}{source_note}:\n\n{summary}\n\nThis is analysis, not financial advice."
        except Exception as e:
            raise ToolError(f"Analysis failed for {ticker}: {e}") from e

    @function_tool
    async def compare_tickers(self, tickers: str):
        """Compare multiple tickers side by side on key intraday metrics.

        Args:
            tickers: Comma-separated list of ticker symbols, e.g. "AAPL,MSFT,GOOGL".
        """
        try:
            ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
            if len(ticker_list) < 2:
                return "Please provide at least two tickers to compare."
            if len(ticker_list) > 6:
                ticker_list = ticker_list[:6]

            quotes = await fetch_quotes_bulk(ticker_list)
            lines = [f"Comparing {len(quotes)} tickers:\n"]
            lines.append(
                f"{'TICKER':<8} {'PRICE':>10} {'CHG%':>8} {'HIGH':>10} {'LOW':>10}"
            )
            lines.append("-" * 50)
            for q in quotes:
                sign = "+" if q["change_pct"] >= 0 else ""
                lines.append(
                    f"{q['ticker']:<8} ${q['price']:>9,.2f} {sign}{q['change_pct']:>6.2f}%"
                    f" ${q['high']:>9,.2f} ${q['low']:>9,.2f}"
                )

            # Best/worst
            best = max(quotes, key=lambda x: x["change_pct"])
            worst = min(quotes, key=lambda x: x["change_pct"])
            lines.append(
                f"\nStrongest: {best['ticker']} (+{best['change_pct']:.2f}%)"
                f"  |  Weakest: {worst['ticker']} ({worst['change_pct']:+.2f}%)"
            )
            return "\n".join(lines)
        except Exception as e:
            raise ToolError(f"Comparison failed: {e}") from e

    @function_tool
    async def return_to_beru(self, summary: str):
        """Hand voice control back to Beru when the analysis task is complete.

        Args:
            summary: Brief summary of the analysis performed.
        """
        from agent import Assistant

        return (
            Assistant(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)),
            f"Analyst session complete: {summary}",
        )
