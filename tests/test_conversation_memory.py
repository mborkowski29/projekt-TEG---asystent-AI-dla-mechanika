
import uuid

from langchain_core.messages import HumanMessage, AIMessage

from ai.workflow import graph


def test_conversation_memory():
    """Sprawdza, czy LangGraph zapamiętuje wiadomości w rozmowie."""

    # Każde uruchomienie testu otrzymuje osobny identyfikator rozmowy.
    config = {
        "configurable": {
            "thread_id": f"test_pamieci_{uuid.uuid4()}"
        }
    }

    # Pierwsza wiadomość użytkownika.
    graph.update_state(
        config,
        {
            "messages": [
                HumanMessage(content="Mam Volkswagena Passata B7 2.0 TDI CBAB.")
            ]
        }
    )

    # Druga wiadomość użytkownika.
    graph.update_state(
        config,
        {
            "messages": [
                AIMessage(content="Rozumiem. W czym mogę pomóc?"),
                HumanMessage(content="Silnik traci moc podczas przyspieszania.")
            ]
        }
    )

    # Odczytanie zapisanej historii.
    state = graph.get_state(config)

    messages = state.values["messages"]

    assert len(messages) == 3
    assert "Passata B7" in messages[0].content
    assert "traci moc" in messages[2].content

    print("Historia rozmowy została zapisana poprawnie.")
    print("Liczba wiadomości:", len(messages))


if __name__ == "__main__":
    test_conversation_memory()
