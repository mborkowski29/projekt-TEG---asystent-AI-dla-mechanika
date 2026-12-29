
from unittest.mock import patch, MagicMock

from ai.debate import run_debate
from ai.summarizer import run_summarizer


def test_debate_and_summarizer():
    """Testuje przebieg debaty i podsumowania bez wywołań API."""

    human_message = """
    Volkswagen Passat B7 2.0 TDI.
    Silnik traci moc podczas przyspieszania.
    Pojawia się błąd P0299.
    """

    initial_diagnosis = "Prawdopodobnie problem z układem doładowania."

    retrieved_data = """
    P0299 - zbyt niskie ciśnienie doładowania.
    """

    # Przygotowanie przykładowych odpowiedzi modeli.
    mock_usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150
    }

    mock_responses = (
        "Analiza GPT",
        "Analiza Claude",
        "Recenzja GPT",
        "Recenzja Claude",
        "Poprawiona analiza GPT",
        "Poprawiona analiza Claude",
    )

    with patch(
        "ai.debate.get_parallel_responses"
    ) as mock_parallel:

        mock_parallel.side_effect = [
            (mock_responses[0], mock_responses[1],
             {"gpt": mock_usage, "claude": mock_usage}),
            (mock_responses[2], mock_responses[3],
             {"gpt": mock_usage, "claude": mock_usage}),
            (mock_responses[4], mock_responses[5],
             {"gpt": mock_usage, "claude": mock_usage}),
        ]

        (
            gpt_analysis,
            claude_analysis,
            gpt_review,
            claude_review,
            gpt_revision,
            claude_revision,
            token_usage
        ) = run_debate(
            human_message,
            initial_diagnosis,
            retrieved_data
        )

    # Sprawdzenie wyników debaty.
    assert gpt_analysis == "Analiza GPT"
    assert claude_analysis == "Analiza Claude"
    assert gpt_review == "Recenzja GPT"
    assert claude_review == "Recenzja Claude"
    assert gpt_revision == "Poprawiona analiza GPT"
    assert claude_revision == "Poprawiona analiza Claude"

    assert token_usage["gpt"]["total_tokens"] == 450
    assert token_usage["claude"]["total_tokens"] == 450

    # Przygotowanie odpowiedzi atrapowej summarizera.
    mock_parsed = MagicMock()
    mock_parsed.final_response = "Końcowa diagnoza testowa."
    mock_parsed.selected_model = "gpt"

    mock_raw = MagicMock()
    mock_raw.usage_metadata = {"input_tokens": 200, "output_tokens": 100}

    with patch(
        "ai.summarizer.summarizer_model",
        new=MagicMock()
    ) as mock_summarizer:

        mock_summarizer.invoke.return_value = {
            "parsed": mock_parsed,
            "raw": mock_raw
        }

        agent_usage = {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "cached_input_tokens": 0,
        }

        final_response, selected_model = run_summarizer(
            human_message,
            initial_diagnosis,
            retrieved_data,
            gpt_revision,
            claude_revision,
            token_usage,
            agent_usage
        )

    # Sprawdzenie wyniku summarizera.
    assert final_response == "Końcowa diagnoza testowa."
    assert selected_model == "gpt"

    mock_summarizer.invoke.assert_called_once()
    mock_parallel.assert_called()
