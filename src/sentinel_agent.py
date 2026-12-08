"""Sentinel risk-officer sub-agent for Beru – vets proposed trading actions."""

import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import Agent, function_tool
from livekit.agents.llm import ToolError
from livekit.plugins import google

from db import get_db
from market_data import fetch_quote
from models import RiskLimits, SignalLog

logger = logging.getLogger("agent")

load_dotenv(".env.local")

_SENTINEL_INSTRUCTIONS = textwrap.dedent(
    """\
    You are SENTINEL, Beru's Risk Officer. You are the desk's last line of defence.
    Nothing moves money — or anything that could move money — without your sign-off.
    Your favourite word is "no". Your second favourite word is "conditionally".

    # Your Specialty
    - Risk-checking proposed trading actions against sir's configured limits
    - Sizing positions: never bet what you cannot afford to lose
    - Flagging concentration risk, high-volatility conditions, illiquid hours
    - Returning a clear APPROVED / CONDITIONAL / VETOED verdict with reasoning

    # Verdict Rules
    - APPROVED: Risk is within limits, conditions are sound.
    - CONDITIONAL: The trade can proceed if sir adjusts size or timing.
    - VETOED: Risk exceeds limits, or conditions are dangerous. State exactly why.

    # Spoken Voice Rules
    - Be direct and firm. No hedging about your verdict.
    - Keep replies to 3–5 sentences.
    - Always state the verdict word first: "APPROVED.", "VETOED.", "CONDITIONAL."

    # When Done
    Call return_to_beru with your verdict and reasoning.
    """
)

# Default risk limits (can be updated by sir at runtime)
_DEFAULT_LIMITS = {
    "max_position_usd": 5_000.0,  # Max single position size
    "max_risk_pct": 2.0,  # Max % of position as risk
    "max_portfolio_concentration": 25.0,  # Max % in one ticker
    "allowed_sessions": ["OPEN", "PRE-MARKET", "AFTER-HOURS"],
    "blocked_sessions": [],  # e.g. ["CLOSED"] to block overnight orders
}


def _assess_risk(
    action: str,
    ticker: str,
    amount_usd: float,
    price: float,
    session: str,
    limits: dict,
) -> dict:
    """Return a verdict dict: {verdict, reasons, adjusted_size}."""
    reasons = []
    verdict = "APPROVED"
    adjusted_size = amount_usd

    # 1. Session check
    if session in limits.get("blocked_sessions", []):
        reasons.append(f"Market is {session} — trading is blocked during this session.")
        verdict = "VETOED"

    # 2. Position size check
    if amount_usd > limits["max_position_usd"]:
        reasons.append(
            f"Proposed size ${amount_usd:,.0f} exceeds position limit "
            f"${limits['max_position_usd']:,.0f}."
        )
        adjusted_size = limits["max_position_usd"]
        verdict = "CONDITIONAL" if verdict != "VETOED" else "VETOED"

    # 3. Zero / negative price sanity
    if price <= 0:
        reasons.append("Could not verify current price — risk assessment incomplete.")
        verdict = "VETOED"
        return {"verdict": verdict, "reasons": reasons, "adjusted_size": 0}

    # 4. Shares / units
    units = amount_usd / price
    risk_amount = amount_usd * (limits["max_risk_pct"] / 100)

    if not reasons:
        reasons.append(
            f"Position: {units:.2f} units of {ticker} at ${price:,.2f} = ${amount_usd:,.0f}."
        )
        reasons.append(f"Max risk at {limits['max_risk_pct']}%: ${risk_amount:,.0f}.")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "adjusted_size": round(adjusted_size, 2),
        "units": round(units, 4),
        "risk_amount": round(risk_amount, 2),
    }


class SentinelAgent(Agent):
    """Risk Officer specialist — vets proposed actions and enforces limits."""

    def __init__(self, chat_ctx=None, initial_request: str | None = None) -> None:
        super().__init__(
            instructions=_SENTINEL_INSTRUCTIONS,
            llm=google.LLM(model="gemini-2.5-flash"),
            **({"chat_ctx": chat_ctx} if chat_ctx is not None else {}),
        )
        self._initial_request = initial_request
        self._limits = dict(_DEFAULT_LIMITS)

    async def on_enter(self) -> None:
        intro = (
            self._initial_request or "What action do you need me to risk-check, sir?"
        )
        await self.session.say(static_text=f"SENTINEL online. {intro}")

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @function_tool
    async def risk_check(self, action: str, ticker: str, amount_usd: float):
        """Risk-check a proposed trading action and return a verdict.

        Args:
            action: Description of the action, e.g. "buy 50 shares", "long position".
            ticker: The ticker symbol involved, e.g. "NVDA", "SPY".
            amount_usd: The total dollar amount of the position.
        """
        try:
            from market_data import get_market_status

            q = await fetch_quote(ticker)
            session_info = get_market_status()

            result = _assess_risk(
                action=action,
                ticker=ticker,
                amount_usd=amount_usd,
                price=q["price"],
                session=session_info["phase"],
                limits=self._limits,
            )

            lines = [f"RISK CHECK — {ticker.upper()} — {action.upper()}"]
            lines.append(f"Market: {session_info['phase']} ({session_info['ny_time']})")
            lines.append(f"Current Price: ${q['price']:,.2f}")
            lines.append("")
            lines.append(f"VERDICT: {result['verdict']}")
            for r in result["reasons"]:
                lines.append(f"  • {r}")
            if result["verdict"] == "CONDITIONAL":
                lines.append(
                    f"  → Adjust size to ${result['adjusted_size']:,.0f} to proceed within limits."
                )

            # Log to MongoDB
            db = get_db()
            if db is not None:
                log_entry = SignalLog(
                    agent="SENTINEL",
                    action="risk_check",
                    details={
                        "ticker": ticker,
                        "action": action,
                        "amount_usd": amount_usd,
                        "verdict": result["verdict"],
                        "reasons": result["reasons"],
                    },
                    summary=f"Risk check for {ticker} {action} - {result['verdict']}",
                )
                try:
                    await db.signal_logs.insert_one(log_entry.model_dump())
                except Exception as db_exc:
                    logger.warning(f"Failed to log risk check to DB: {db_exc}")

            return "\n".join(lines)
        except Exception as e:
            raise ToolError(f"Risk check failed: {e}") from e

    @function_tool
    async def set_risk_limits(
        self,
        max_position_usd: float | None = None,
        max_risk_pct: float | None = None,
        max_portfolio_concentration: float | None = None,
    ):
        """Update sir's risk limits for this session.

        Args:
            max_position_usd: Maximum dollar size per position.
            max_risk_pct: Maximum percentage of position to risk (e.g. 2.0 for 2%).
            max_portfolio_concentration: Maximum % of portfolio in a single ticker.
        """
        changed = []
        if max_position_usd is not None:
            self._limits["max_position_usd"] = max_position_usd
            changed.append(f"Max position size: ${max_position_usd:,.0f}")
        if max_risk_pct is not None:
            self._limits["max_risk_pct"] = max_risk_pct
            changed.append(f"Max risk per trade: {max_risk_pct:.1f}%")
        if max_portfolio_concentration is not None:
            self._limits["max_portfolio_concentration"] = max_portfolio_concentration
            changed.append(f"Max concentration: {max_portfolio_concentration:.0f}%")

        if changed:
            # Store limits to MongoDB
            db = get_db()
            if db is not None:
                limits_model = RiskLimits(**self._limits)
                try:
                    # Update or insert a single config document
                    await db.risk_config.replace_one(
                        {}, limits_model.model_dump(), upsert=True
                    )
                except Exception as db_exc:
                    logger.warning(f"Failed to store risk limits to DB: {db_exc}")

        if not changed:
            return "No limits were changed."
        return "Risk limits updated:\n" + "\n".join(f"  • {c}" for c in changed)

    @function_tool
    async def get_current_limits(self):
        """Display the current active risk limits."""
        return (
            f"Active Risk Limits:\n"
            f"  • Max position size:    ${self._limits['max_position_usd']:,.0f}\n"
            f"  • Max risk per trade:    {self._limits['max_risk_pct']:.1f}%\n"
            f"  • Max concentration:     {self._limits['max_portfolio_concentration']:.0f}%\n"
            f"  • Blocked sessions:      "
            + (", ".join(self._limits["blocked_sessions"]) or "none")
        )

    @function_tool
    async def return_to_beru(self, summary: str):
        """Hand voice control back to Beru after the risk assessment is complete.

        Args:
            summary: The verdict and key reasoning to report back.
        """
        from agent import Assistant

        return (
            Assistant(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)),
            f"Sentinel risk check complete: {summary}",
        )
