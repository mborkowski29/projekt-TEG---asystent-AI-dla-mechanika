
from typing import Literal
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver

from ai.orchestrator import classify_message
from ai.other import run_other
from ai.diagnostics_pipeline import run_diagnostics_pipeline
from vin.vin_handler import handle_vin


class State(MessagesState):
    human_message: str
    task: str
    response: str


def classify(state: State):
    return {"task": classify_message(state["messages"])}


def vin(state: State):
    response = handle_vin(state["human_message"])
    return {
        "response": response,
        "messages": [AIMessage(content=response)]
    }


def diagnostics(state: State):
    response = run_diagnostics_pipeline(
        state["human_message"],
        state["messages"]
    )
    return {
        "response": response,
        "messages": [AIMessage(content=response)]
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
memory = MemorySaver()

graph = builder.compile(checkpointer=memory)
