
from unittest.mock import patch, MagicMock

from langchain_core.messages import HumanMessage

from ai.diagnostics_pipeline import run_diagnostics_pipeline


def run_pipeline_with_mocks(search_decision, search_error=None):
    """Uruchamia pipeline z zamockowanymi usługami zewnętrznymi."""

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
            "total_tokens": 450,
        },
        "claude": {
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450,
        },
    }

    mock_web_search = MagicMock()

    if search_error:
        mock_web_search.invoke.side_effect = search_error
    else:
        mock_web_search.invoke.return_value = [
            {
                "title": "Przykładowy wynik diagnostyczny",
                "url": "https://example.com/diagnostyka",
                "content": "Informacje o błędzie P0299.",
            }
        ]

    with (
        patch(
            "ai.diagnostics_pipeline.run_diagnostics_agent",
            return_value=(
                "Wstępna diagnoza testowa.",
                "Dane z lokalnej bazy wiedzy.",
                {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "cached_input_tokens": 0,
                },
            ),
        ) as mock_agent,
        patch(
            "ai.diagnostics_pipeline.web_search_tool",
            new=mock_web_search,
        ),
        patch(
            "ai.diagnostics_pipeline.build_search_query",
            return_value="Volkswagen Passat B7 P0299",
        ) as mock_query,
        patch(
            "ai.diagnostics_pipeline.should_search_web",
            return_value=search_decision,
        ) as mock_decision,
        patch(
            "ai.diagnostics_pipeline.filter_tavily_results",
            return_value="Przefiltrowane dane diagnostyczne.",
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
                token_usage,
            ),
        ) as mock_debate,
        patch(
            "ai.diagnostics_pipeline.run_summarizer",
            return_value=("Końcowa diagnoza testowa.", "gpt"),
        ) as mock_summarizer,
    ):
        result = run_diagnostics_pipeline(
            human_message,
            messages,
        )

    return (
        result,
        mock_agent,
        mock_web_search,
        mock_query,
        mock_decision,
        mock_filter,
        mock_debate,
        mock_summarizer,
    )


def test_diagnostics_pipeline_with_web_search():
    """Sprawdza pipeline, gdy wyszukiwanie internetowe jest potrzebne."""

    (
        result,
        mock_agent,
        mock_web_search,
        mock_query,
        mock_decision,
        mock_filter,
        mock_debate,
        mock_summarizer,
    ) = run_pipeline_with_mocks(
        (True, "Brak wystarczających danych lokalnych."),
    )

    assert result == ("Końcowa diagnoza testowa.", "gpt")

    mock_agent.assert_called_once()
    mock_decision.assert_called_once()
    mock_query.assert_called_once()
    mock_web_search.invoke.assert_called_once()
    mock_filter.assert_called_once()
    mock_debate.assert_called_once()
    mock_summarizer.assert_called_once()


def test_diagnostics_pipeline_without_web_search():
    """Sprawdza pipeline, gdy lokalne dane wystarczają."""

    (
        result,
        mock_agent,
        mock_web_search,
        mock_query,
        mock_decision,
        mock_filter,
        mock_debate,
        mock_summarizer,
    ) = run_pipeline_with_mocks(
        (False, "Dane lokalne wystarczają."),
    )

    assert result == ("Końcowa diagnoza testowa.", "gpt")

    mock_agent.assert_called_once()
    mock_decision.assert_called_once()

    # Tavily i budowanie zapytania nie powinny zostać uruchomione.
    mock_query.assert_not_called()
    mock_web_search.invoke.assert_not_called()

    # Pozostałe etapy nadal muszą działać.
    mock_filter.assert_called_once()
    mock_debate.assert_called_once()
    mock_summarizer.assert_called_once()


def test_diagnostics_pipeline_when_web_search_fails():
    """Sprawdza, czy błąd Tavily nie przerywa diagnostyki."""

    (
        result,
        mock_agent,
        mock_web_search,
        mock_query,
        mock_decision,
        mock_filter,
        mock_debate,
        mock_summarizer,
    ) = run_pipeline_with_mocks(
        (True, "Potrzebne są dodatkowe dane."),
        search_error=RuntimeError("Błąd połączenia z Tavily"),
    )

    assert result == ("Końcowa diagnoza testowa.", "gpt")

    mock_agent.assert_called_once()
    mock_decision.assert_called_once()
    mock_query.assert_called_once()
    mock_web_search.invoke.assert_called_once()

    # Pipeline kontynuuje działanie pomimo błędu wyszukiwarki.
    mock_filter.assert_called_once()
    mock_debate.assert_called_once()
    mock_summarizer.assert_called_once()


if __name__ == "__main__":
    test_diagnostics_pipeline_with_web_search()
    test_diagnostics_pipeline_without_web_search()
    test_diagnostics_pipeline_when_web_search_fails()
