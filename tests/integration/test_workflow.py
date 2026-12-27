
from unittest.mock import patch

from langchain_core.messages import HumanMessage


def test_workflow(graph):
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

    assert result["task"] == "other"

    assert result["response"] == "Wynik działania: 11"

    mock_classifier.assert_called_once()
    mock_other.assert_called_once_with(human_message)

    assert result["messages"][-1].content == "Wynik działania: 11"


def test_classification_only_once(graph):
    config = {
        "configurable": {"thread_id": "diagnostics_test"}
    }

    with (
        patch(
            "ai.workflow.classify_message",
            return_value="diagnostics"
        ) as classifier,
        patch(
            "ai.workflow.run_diagnostics_pipeline",
            return_value=("Pierwsza diagnoza", "gpt")
        ) as pipeline,
        patch(
            "ai.workflow.run_selected_model",
            return_value="Kontynuacja diagnozy"
        ) as selected_model
    ):
        graph.invoke(
            {
                "human_message": "Samochód traci moc",
                "messages": [
                    HumanMessage(content="Samochód traci moc")
                ]
            },
            config=config
        )

        result = graph.invoke(
            {
                "human_message": "Tylko na zimnym silniku",
                "messages": [
                    HumanMessage(content="Tylko na zimnym silniku")
                ]
            },
            config=config
        )

    classifier.assert_called_once()
    pipeline.assert_called_once()
    selected_model.assert_called_once()

    assert result["task"] == "diagnostics"
    assert result["selected_model"] == "gpt"
    assert result["response"] == "Kontynuacja diagnozy"


def test_independent_conversation_categories(graph):
    with (
        patch(
            "ai.workflow.classify_message",
            side_effect=["vin", "other"]
        ) as classifier,
        patch(
            "ai.workflow.handle_vin",
            return_value="Dane pojazdu"
        ),
        patch(
            "ai.workflow.run_other",
            return_value="Wynik: 4"
        )
    ):
        first = graph.invoke(
            {
                "human_message": "Rozkoduj VIN",
                "messages": [
                    HumanMessage(content="Rozkoduj VIN")
                ]
            },
            config={
                "configurable": {"thread_id": "conversation_1"}
            }
        )

        second = graph.invoke(
            {
                "human_message": "Ile to 2+2?",
                "messages": [
                    HumanMessage(content="Ile to 2+2?")
                ]
            },
            config={
                "configurable": {"thread_id": "conversation_2"}
            }
        )

    

    
    assert classifier.call_count == 2
    assert first["task"] == "vin"
    assert second["task"] == "other"

def test_vin_conversation_context(graph):
    config = {
        "configurable": {"thread_id": "vin_context_test"}
    }

    first_message = "Rozkoduj VIN 1HGCM82633A004352"
    first_response = "Honda Accord 2003, silnik 3.0 l"
    second_message = "Jaką pojemność ma silnik?"

    with (
        patch(
            "ai.workflow.classify_message",
            return_value="vin"
        ) as classifier,
        patch(
            "ai.workflow.handle_vin",
            side_effect=[
                first_response,
                "Silnik ma pojemność 3.0 l"
            ]
        ) as handler
    ):
        graph.invoke(
            {
                "human_message": first_message,
                "messages": [
                    HumanMessage(content=first_message)
                ]
            },
            config=config
        )

        result = graph.invoke(
            {
                "human_message": second_message,
                "messages": [
                    HumanMessage(content=second_message)
                ]
            },
            config=config
        )

    history = handler.call_args.args[0]

    assert len(history) == 3
    assert history[0].content == first_message
    assert history[1].content == first_response
    assert history[2].content == second_message

    assert result["task"] == "vin"
    assert result["response"] == "Silnik ma pojemność 3.0 l"

    classifier.assert_called_once()
    assert handler.call_count == 2