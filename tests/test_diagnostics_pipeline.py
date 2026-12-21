
from unittest.mock import patch, MagicMock

from langchain_core.messages import HumanMessage

from ai.diagnostics_pipeline import run_diagnostics_pipeline


def test_diagnostics_pipeline():
    """Testuje cały pipeline diagnostyczny bez wywołań zewnętrznych usług."""

    human_message = """
    Volkswagen Passat B7 2.0 TDI.
    Silnik traci moc podczas przyspieszania.
    Pojawia się błąd P0299.
    """

    messages = [HumanMessage(content=human_message)]

    token_usage = {
        "gpt": {
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450
        },
        "claude": {
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450
        }
    }

    mock_web_search = MagicMock()
    mock_web_search.invoke.return_value = [
        {
            "title": "Przykładowy wynik diagnostyczny",
            "url": "https://example.com/diagnostyka",
            "content": "Informacje o błędzie P0299."
        }
    ]

    with (
        patch(
            "ai.diagnostics_pipeline.run_diagnostics_agent",
            return_value=(
                "Wstępna diagnoza testowa.",
                "Dane z lokalnej bazy wiedzy."
            )
        ) as mock_agent,
        patch(
            "ai.diagnostics_pipeline.web_search_tool",
            new=mock_web_search
        ),
        patch(
            "ai.diagnostics_pipeline.build_search_query",
            return_value="Volkswagen Passat B7 P0299"
        ) as mock_query,
        patch(
            "ai.diagnostics_pipeline.filter_tavily_results",
            return_value="Przefiltrowane dane diagnostyczne."
        ) as mock_filter,
        patch(
            "ai.diagnostics_pipeline.run_debate",
            return_value=(
                "Analiza GPT",
                "Analiza Claude",
                "Recenzja GPT",
                "Recenzja Claude",
                "Poprawiona analiza GPT",
                "Poprawiona analiza Claude",
                token_usage
            )
        ) as mock_debate,
        patch(
            "ai.diagnostics_pipeline.run_summarizer",
            return_value=("Końcowa diagnoza testowa.", "gpt")
        ) as mock_summarizer
    ):

        final_response, selected_model = run_diagnostics_pipeline(
            human_message,
            messages
        )

    # Sprawdzenie końcowego wyniku.
    assert final_response == "Końcowa diagnoza testowa."
    assert selected_model == "gpt"

    # Sprawdzenie kolejnych etapów pipeline.
    mock_agent.assert_called_once_with(messages)
    mock_query.assert_called_once_with(human_message)
    mock_web_search.invoke.assert_called_once()
    mock_filter.assert_called_once()
    mock_debate.assert_called_once()
    mock_summarizer.assert_called_once()
