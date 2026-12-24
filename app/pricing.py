"""Configurable multi-model USD pricing map (per 1M tokens).

Local Ollama inference is free to run on your machine; these reference rates
estimate what equivalent API inference would cost across models.
"""

from __future__ import annotations

# USD per 1,000,000 tokens
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    # Qwen family
    "qwen2.5:0.5b": {"input": 0.03, "output": 0.06},
    "qwen2.5:1.5b": {"input": 0.05, "output": 0.15},
    "qwen2.5": {"input": 0.10, "output": 0.30},
    "qwen3.5:4b": {"input": 0.15, "output": 0.60},
    "qwen3.5": {"input": 0.15, "output": 0.60},
    # Llama family
    "llama3.2:1b": {"input": 0.05, "output": 0.10},
    "llama3.2:3b": {"input": 0.06, "output": 0.18},
    "llama3.2": {"input": 0.10, "output": 0.25},
    "llama3.1": {"input": 0.20, "output": 0.60},
    # Mistral / Gemma / Phi
    "mistral": {"input": 0.25, "output": 0.75},
    "gemma2": {"input": 0.10, "output": 0.30},
    "phi3": {"input": 0.10, "output": 0.30},
    # Cloud reference models (when using cloud:<model> prefix)
    "cloud:gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "cloud:gpt-4o": {"input": 2.50, "output": 10.00},
    "cloud:claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "cloud:default": {"input": 0.50, "output": 1.50},
    # Fallback for any unmapped model
    "default": {"input": 0.20, "output": 0.60},
}


def get_model_pricing(model: str) -> dict[str, float]:
    """Return {input, output} USD-per-1M-token rates for a model name."""
    normalized = (model or "").strip().lower()
    if normalized in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[normalized]

    # Match base name before tag (e.g. "qwen3.5:4b" -> "qwen3.5")
    if normalized.startswith("cloud:"):
        return MODEL_PRICING_USD_PER_1M["cloud:default"]

    base_name = normalized.split(":", 1)[0]
    if base_name in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[base_name]

    # Prefix match fallback (longest key first to be deterministic)
    for key in sorted(MODEL_PRICING_USD_PER_1M, key=len, reverse=True):
        if key != "default" and normalized.startswith(key):
            return MODEL_PRICING_USD_PER_1M[key]

    return MODEL_PRICING_USD_PER_1M["default"]


def calculate_cost(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Calculate estimated USD cost for a single LLM call."""
    rates = get_model_pricing(model)
    input_cost = (max(0, prompt_tokens) / 1_000_000) * rates["input"]
    output_cost = (max(0, completion_tokens) / 1_000_000) * rates["output"]
    return round(input_cost + output_cost, 8)
