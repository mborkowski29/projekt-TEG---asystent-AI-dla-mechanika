
from typing import Literal
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph, MessagesState

import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver

from ai.orchestrator import classify_message
from ai.other import run_other
from ai.diagnostics_pipeline import run_diagnostics_pipeline
from ai.debate import run_selected_model
from vin.vin_handler import handle_vin


class State(MessagesState):
    human_message: str
    task: str
    response: str
    selected_model: str


def classify(state: State):
    if state.get("task"):
        return {"task": state["task"]}
    return {"task": classify_message(state["messages"])}


def vin(state: State):
    response = handle_vin(state["human_message"])
    return {
        "response": response,
        "messages": [AIMessage(content=response)]
    }


def diagnostics(state: State):
    selected_model = state.get("selected_model")

    # Jeśli model został już wybrany, kontynuujemy rozmowę.
    if selected_model:
        response = run_selected_model(
            selected_model,
            state["messages"]
        )

        return {
            "response": response,
            "messages": [AIMessage(content=response)]
        }

    # Pierwsza diagnoza - uruchamiamy pełny pipeline.
    final_response, selected_model = run_diagnostics_pipeline(
        state["human_message"],
        state["messages"]
    )

    print("\n========== MODEL WYBRANY DO DALSZEJ ROZMOWY ==========\n")
    print(selected_model)

    return {
        "response": final_response,
        "selected_model": selected_model,
        "messages": [AIMessage(content=final_response)]
    }


def other(state: State):
    response = run_other(state["human_message"])
    return {
        "response": response,
        "messages": [AIMessage(content=response)]
    }


def route(state: State) -> Literal["vin", "diagnostics", "other"]:
    return state["task"]


builder = StateGraph(State)

builder.add_node("classify", classify)
builder.add_node("vin", vin)
builder.add_node("diagnostics", diagnostics)
builder.add_node("other", other)

builder.add_edge(START, "classify")

builder.add_conditional_edges("classify", route)

builder.add_edge("vin", END)
builder.add_edge("diagnostics", END)
builder.add_edge("other", END)

# Zapamiętywanie stanu rozmowy.
storage_path = Path(__file__).resolve().parent.parent / "storage"
storage_path.mkdir(parents=True, exist_ok=True)

database_path = storage_path / "stan_wykonania.db"

connection = sqlite3.connect(
    database_path,
    check_same_thread=False
)

memory = SqliteSaver(connection)

graph = builder.compile(checkpointer=memory)