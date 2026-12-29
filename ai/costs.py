
"""Funkcje do obliczania szacunkowych kosztów modeli AI."""

MODEL_PRICES = {
    "gpt": {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 4.50
    },
    "claude": {
        "input": 0.10,
        "cached_input": 0.01,
        "output": 0.50
    }
}


def empty_usage() -> dict:
    """Tworzy pusty licznik zużycia tokenów."""
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0
    }


def extract_usage(usage_metadata: dict | None) -> dict:
    """
    Odczytuje zużycie tokenów z metadanych odpowiedzi modelu.
    Uwzględnia również tokeny odczytane z pamięci podręcznej.
    """
    if not usage_metadata:
        return empty_usage()

    input_tokens = usage_metadata.get("input_tokens", 0)
    output_tokens = usage_metadata.get("output_tokens", 0)

    input_details = usage_metadata.get("input_token_details") or {}

    cached_tokens = input_details.get(
        "cache_read",
        input_details.get("cached_tokens", 0)
    )

    cached_tokens = min(cached_tokens, input_tokens)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage_metadata.get(
            "total_tokens",
            input_tokens + output_tokens
        ),
        "cached_input_tokens": cached_tokens
    }


def add_usage(total: dict, new_usage: dict) -> dict:
    """Dodaje zużycie tokenów z kolejnego wywołania modelu."""
    for key in total:
        total[key] += new_usage.get(key, 0)

    return total


def calculate_model_cost(model_name: str, usage: dict) -> dict:
    """
    Oblicza szacunkowy koszt modelu.
    Ceny podane są za milion tokenów.
    """

    if model_name not in MODEL_PRICES:
        raise ValueError("Nieznany model do obliczenia kosztu.")

    prices = MODEL_PRICES[model_name]

    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    cached_tokens = min(
        usage.get("cached_input_tokens", 0),
        input_tokens
    )
    regular_tokens = input_tokens - cached_tokens

    input_cost = (
        regular_tokens / 1_000_000
    ) * prices["input"]

    cached_cost = (
        cached_tokens / 1_000_000
    ) * prices["cached_input"]

    output_cost = (
        output_tokens / 1_000_000
    ) * prices["output"]

    return {
        "input_cost": input_cost,
        "cached_input_cost": cached_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + cached_cost + output_cost
    }


def calculate_total_cost(token_usage: dict) -> dict:
    """Oblicza koszty GPT i Claude na podstawie łącznego zużycia tokenów."""

    costs = {}

    for model_name in MODEL_PRICES:
        usage = token_usage.get(model_name, empty_usage())
        costs[model_name] = calculate_model_cost(model_name, usage)

    costs["total"] = sum(
        costs[name]["total_cost"]
        for name in MODEL_PRICES
    )

    return costs
