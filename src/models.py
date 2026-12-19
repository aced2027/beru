"""Pydantic models for MongoDB documents."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class BaseDBModel(BaseModel):
    """Base model with timestamp fields."""

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SignalLog(BaseDBModel):
    """Log entry for an agent's signal or action."""

    agent: str = Field(..., description="The name of the agent (e.g., ATLAS, SENTINEL)")
    action: str = Field(
        ..., description="The action performed (e.g., risk_check, get_quote)"
    )
    details: dict[str, Any] = Field(
        default_factory=dict, description="Structured details of the action"
    )
    summary: str = Field(..., description="Text summary of the outcome")


class RiskLimits(BaseDBModel):
    """Configured risk limits for the desk."""

    max_position_usd: float
    max_risk_pct: float
    max_portfolio_concentration: float
    blocked_sessions: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
