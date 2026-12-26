from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from ai.other import limit_response, run_other


@pytest.mark.parametrize(
    "response, expected",
    [
        ("", ""),
        ("Pierwsze zdanie.", "Pierwsze zdanie."),
        (
            "Pierwsze zdanie. Drugie zdanie.",
            "Pierwsze zdanie. Drugie zdanie."
        ),
        (
            "Pierwsze zdanie. Drugie zdanie. Trzecie zdanie.",
            "Pierwsze zdanie. Drugie zdanie."
        ),
        (
            "Przykłady to m.in. auta elektryczne. Są ciche.",
            "Przykłady to m.in. auta elektryczne. Są ciche."
        ),
        (
            "Silnik ma 2.0 l pojemności. Ma cztery cylindry.",
            "Silnik ma 2.0 l pojemności. Ma cztery cylindry."
        )
    ]
)
def test_limit_response(response, expected):
    assert limit_response(response) == expected


def test_other_without_correction():
    response = "To pytanie jest poza moją specjalizacją, ale wynik to 120."

    with patch("ai.other.model") as model:
        model.invoke.return_value = AIMessage(content=response)

        result = run_other("Ile to 15 razy 8?")

        assert result == response
        assert model.invoke.call_count == 1


def test_other_with_correction():
    long_response = (
        "To pytanie jest poza moją specjalizacją. "
        "Pierwsza informacja. Druga informacja."
    )

    corrected_response = (
        "To pytanie jest poza moją specjalizacją. "
        "Oto krótkie podsumowanie."
    )

    with patch("ai.other.model") as model:
        model.invoke.side_effect = [
            AIMessage(content=long_response),
            AIMessage(content=corrected_response)
        ]

        result = run_other("Napisz długą odpowiedź")

        assert result == corrected_response
        assert model.invoke.call_count == 2