"""Per-model cost estimation.

OpenAI-compatible APIs return exact token usage; providers that do not report
usage fall back to a 4-chars-per-token estimate. Prices are USD per 1M tokens
and can be overridden without code changes via evalh/cost.py's PRICES table.
"""

# USD per 1M tokens: (input, output). Update as vendors reprice.
PRICES = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def estimate_tokens(text: str) -> int:
    """Rough token count when an API does not report usage (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


def price_for(model: str):
    """(input, output) USD per 1M tokens, or None if the model is unpriced."""
    if model in PRICES:
        return PRICES[model]
    for known, price in PRICES.items():  # dated variants like gpt-4o-2024-08-06
        if model.startswith(known + "-"):
            return price
    return None


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
