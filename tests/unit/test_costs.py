import pytest
from ai.costs import (empty_usage,extract_usage,add_usage,calculate_model_cost,calculate_total_cost,)


def test_empty_usage_returns_zero_values():
    """Sprawdza tworzenie pustego licznika tokenów."""

    usage = empty_usage()

    assert usage == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
    }


def test_extract_usage_without_metadata():
    """Sprawdza obsługę braku metadanych."""

    assert extract_usage(None) == empty_usage()


def test_extract_usage_reads_token_counts():
    """Sprawdza odczytywanie podstawowego zużycia tokenów."""

    usage = extract_usage({
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    })

    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["total_tokens"] == 150
    assert usage["cached_input_tokens"] == 0


def test_extract_usage_reads_cached_tokens():
    """Sprawdza odczytywanie tokenów z pamięci podręcznej."""

    usage = extract_usage({
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "input_token_details": {
            "cache_read": 40,
        },
    })

    assert usage["cached_input_tokens"] == 40


def test_add_usage_accumulates_tokens():
    """Sprawdza dodawanie zużycia z kolejnych wywołań."""

    total = empty_usage()

    add_usage(total, {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cached_input_tokens": 20,
    })

    add_usage(total, {
        "input_tokens": 200,
        "output_tokens": 100,
        "total_tokens": 300,
        "cached_input_tokens": 30,
    })

    assert total == {
        "input_tokens": 300,
        "output_tokens": 150,
        "total_tokens": 450,
        "cached_input_tokens": 50,
    }


def test_calculate_gpt_cost():
    """Sprawdza obliczanie kosztu modelu GPT."""

    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cached_input_tokens": 0,
    }

    cost = calculate_model_cost("gpt", usage)

    assert cost["input_cost"] == pytest.approx(0.75)
    assert cost["output_cost"] == pytest.approx(4.50)
    assert cost["total_cost"] == pytest.approx(5.25)


def test_calculate_claude_cost_with_cached_tokens():
    """Sprawdza koszt Claude z uwzględnieniem pamięci podręcznej."""

    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cached_input_tokens": 500_000,
    }

    cost = calculate_model_cost("claude", usage)

    assert cost["input_cost"] == pytest.approx(0.05)
    assert cost["cached_input_cost"] == pytest.approx(0.005)
    assert cost["output_cost"] == pytest.approx(0.50)
    assert cost["total_cost"] == pytest.approx(0.555)


def test_calculate_model_cost_rejects_unknown_model():
    """Sprawdza obsługę nieznanej nazwy modelu."""

    with pytest.raises(ValueError):
        calculate_model_cost("unknown", empty_usage())


def test_calculate_total_cost():
    """Sprawdza sumowanie kosztów obu modeli."""

    token_usage = {
        "gpt": {
            "input_tokens": 1_000_000,
            "output_tokens": 1_000_000,
            "cached_input_tokens": 0,
        },
        "claude": {
            "input_tokens": 1_000_000,
            "output_tokens": 1_000_000,
            "cached_input_tokens": 0,
        },
    }

    costs = calculate_total_cost(token_usage)

    assert costs["gpt"]["total_cost"] == pytest.approx(5.25)
    assert costs["claude"]["total_cost"] == pytest.approx(0.60)
    assert costs["total"] == pytest.approx(5.85)