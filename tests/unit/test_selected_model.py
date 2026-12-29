
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import ai.debate as debate


@pytest.mark.parametrize(
    "selected_model, model_name",
    [
        ("gpt", "gpt_model"),
        ("claude", "claude_model")
    ]
)
def test_selected_model_uses_correct_model_and_tools(
    selected_model,
    model_name
):
    """Sprawdza wybór modelu i przekazanie narzędzi diagnostycznych."""

    messages = [
        HumanMessage(content="Samochód traci moc"),
        AIMessage(content="Możliwa przyczyna to problem z dolotem."),
        HumanMessage(content="Pojawia się też błąd P0299.")
    ]

    expected_response = "Sprawdź szczelność układu doładowania."

    with patch("ai.debate.create_agent") as mock_create_agent:
        mock_agent = mock_create_agent.return_value

        mock_agent.invoke.return_value = {
            "messages": messages + [
                AIMessage(
                    content=expected_response,
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                    }
                )
            ]
        }

        result = debate.run_selected_model(
            selected_model,
            messages
        )

    mock_create_agent.assert_called_once()

    agent_config = mock_create_agent.call_args.kwargs

    assert agent_config["model"] is getattr(
        debate,
        model_name
    )

    assert agent_config["tools"] == [
        debate.search_dtc_tool,
        debate.search_knowledge_tool
    ]

    mock_agent.invoke.assert_called_once_with({
        "messages": messages
    })

    assert result == expected_response


def test_selected_model_rejects_unknown_model():
    """Sprawdza obsługę nieznanej nazwy modelu."""

    with patch("ai.debate.create_agent") as mock_create_agent:
        with pytest.raises(
            ValueError,
            match="Nieznany model"
        ):
            debate.run_selected_model(
                "unknown",
                []
            )

    mock_create_agent.assert_not_called()
