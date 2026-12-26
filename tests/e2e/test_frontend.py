from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ai.workflow as workflow
import conversation_store as store


FRONTEND_PATH = Path(__file__).resolve().parents[2] / "frontend.py"


@pytest.mark.parametrize(
    "message, task, expected_response",
    [
        (
            "Rozkoduj VIN 1HGCM82633A004352",
            "vin",
            "Honda Accord 2003"
        ),
        (
            "Passat B7 traci moc, błąd P0299",
            "diagnostics",
            "Testowa diagnoza samochodu"
        ),
        (
            "Ile to 2+9?",
            "other",
            "Wynik: 11"
        ),
    ]
)
def test_frontend_conversation(
    graph, tmp_path, monkeypatch, message, task, expected_response
):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    monkeypatch.setattr(
        workflow, "classify_message", lambda messages: task
    )
    monkeypatch.setattr(
        workflow, "handle_vin", lambda message: expected_response
    )
    monkeypatch.setattr(
        workflow, "run_other", lambda message: expected_response
    )
    monkeypatch.setattr(
        workflow,
        "run_diagnostics_pipeline",
        lambda message, messages: (expected_response, "gpt")
    )

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    assert not app.exception

    app.chat_input[0].set_value(message).run()

    assert not app.exception
    assert not app.error

    assert len(app.chat_message) == 2
    assert app.chat_message[0].markdown[0].value == message
    assert app.chat_message[1].markdown[0].value == expected_response


def test_conversation_management(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    first_thread = app.session_state.thread_id

    app.text_input[0].set_value("Passat B7")
    next(
        button for button in app.button
        if button.label == "Zapisz nazwę"
    ).click().run()

    assert store.load_conversations()[first_thread]["title"] == "Passat B7"

    next(
        button for button in app.button
        if button.label == "➕ Nowa rozmowa"
    ).click().run()

    second_thread = app.session_state.thread_id

    assert first_thread != second_thread
    assert len(store.load_conversations()) == 2

    app.button(key=f"open_{first_thread}").click().run()

    assert app.session_state.thread_id == first_thread

    app.button(key=f"delete_{second_thread}").click().run()

    assert len(store.load_conversations()) == 1
    assert second_thread not in store.load_conversations()
    assert not app.exception


def test_conversation_limit(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    store.initialize_database()

    for i in range(10):
        store.save_conversation(f"thread_{i}", f"Rozmowa {i}")

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    next(
        button for button in app.button
        if button.label == "➕ Nowa rozmowa"
    ).click().run()

    assert len(store.load_conversations()) == 10
    assert len(app.warning) > 0
    assert "limit" in app.warning[0].value.lower()
    assert not app.exception


def test_frontend_processing_lock(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    app.session_state["is_processing"] = True
    app.run()

    assert all(button.proto.disabled for button in app.button)
    assert app.chat_input[0].proto.disabled
    assert app.text_input[0].proto.disabled
    assert not app.exception


def test_frontend_unlocks_after_success(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    monkeypatch.setattr(
        workflow, "classify_message", lambda messages: "other"
    )

    monkeypatch.setattr(
        workflow, "run_other", lambda message: "Testowa odpowiedź"
    )

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    app.chat_input[0].set_value("Test").run()

    assert not app.session_state["is_processing"]
    assert app.session_state["pending_request"] is None
    assert all(not button.proto.disabled for button in app.button)
    assert not app.chat_input[0].proto.disabled
    assert not app.exception
    assert not app.error


def test_frontend_unlocks_after_error(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATABASE_PATH", tmp_path / "rozmowy.db")
    monkeypatch.setattr(workflow, "graph", graph)

    monkeypatch.setattr(
        workflow, "classify_message", lambda messages: "other"
    )

    def failing_response(message):
        raise RuntimeError("Simulated API error")

    monkeypatch.setattr(workflow, "run_other", failing_response)

    app = AppTest.from_file(str(FRONTEND_PATH))
    app.run()

    app.chat_input[0].set_value("Test błędu API").run()

    assert not app.session_state["is_processing"]
    assert app.session_state["pending_request"] is None
    assert all(not button.proto.disabled for button in app.button)
    assert not app.chat_input[0].proto.disabled
    assert len(app.error) == 1
    assert not app.exception