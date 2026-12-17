"""Turn token counts into dollars."""

from app.config import Settings
from app.llm import Usage


def price_for(model: str, settings: Settings) -> list[float] | None:
    """Prices for a model. Also matches dated snapshots, e.g. 'claude-sonnet-5-5-20261001'
    uses the 'claude-sonnet-5-5' price."""
    if model in settings.model_prices:
        return settings.model_prices[model]
    matches = [k for k in settings.model_prices if model.startswith(k)]
    return settings.model_prices[max(matches, key=len)] if matches else None


def cost_usd(provider: str, model: str, usage: Usage, settings: Settings) -> float | None:
    """Cost of one request, or None when the model's price isn't known."""
    if provider == "ollama" or (provider == "groq" and settings.groq_free_tier):
        return 0.0
    price = price_for(model, settings)
    if price is None or usage.input_tokens is None:
        return None
    total = (usage.input_tokens or 0) * price[0] / 1_000_000 + (usage.output_tokens or 0) * price[1] / 1_000_000
    return round(total, 6)


def with_cost(provider: str, model: str, usage: Usage | None, settings: Settings) -> Usage:
    usage = usage.model_copy() if usage else Usage()
    usage.cost_usd = cost_usd(provider, model, usage, settings)
    return usage
