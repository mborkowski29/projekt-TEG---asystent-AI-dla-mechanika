from typing import TypedDict, Literal
from ai.orchestrator import classify_message
from ai.other import run_other
from ai.diagnostics_pipeline import run_diagnostics_pipeline
from vin.vin_handler import handle_vin
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    human_message: str
    task: str
    response: str

def classify(state: State):
    return {"task": classify_message(state["human_message"])}


def vin(state: State):
    return {"response": handle_vin(state["human_message"])}


def diagnostics(state: State):
    return {"response": run_diagnostics_pipeline(state["human_message"])}


def other(state: State):
    return {"response": run_other(state["human_message"])} 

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

graph = builder.compile()