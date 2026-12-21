
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from ai.workflow import graph


def test_workflow():
    """Testuje działanie grafu LangGraph bez wywołań API."""

    human_message = "Ile to 2+9?"

    messages = [
        HumanMessage(content=human_message)
    ]

    with (
        patch(
            "ai.workflow.classify_message",
            return_value="other"
        ) as mock_classifier,
        patch(
            "ai.workflow.run_other",
            return_value="Wynik działania: 11"
        ) as mock_other
    ):

        result = graph.invoke(
            {
                "human_message": human_message,
                "messages": messages
            },
            config={
                "configurable": {
                    "thread_id": "test_workflow"
                }
            }
        )

    # Sprawdzenie klasyfikacji wiadomości.
    assert result["task"] == "other"

    # Sprawdzenie odpowiedzi.
    assert result["response"] == "Wynik działania: 11"

    # Sprawdzenie wywołania odpowiednich funkcji.
    mock_classifier.assert_called_once()
    mock_other.assert_called_once_with(human_message)

    # Sprawdzenie zapisania odpowiedzi w historii rozmowy.
    assert result["messages"][-1].content == "Wynik działania: 11"
