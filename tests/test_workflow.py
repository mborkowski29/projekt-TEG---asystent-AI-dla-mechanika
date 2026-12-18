from ai.workflow import graph

print(graph.get_graph().draw_mermaid())

messages = [
    "Ile to 2+9?",
    "Rozkoduj VIN 1HGCM82633A004352",
    "Passat B7 2.0 TDI traci moc, błąd P0299"
]

for human_message in messages:
    result = graph.invoke({"human_message": human_message})

    print("\n========== USER ==========")
    print(human_message)

    print("\n========== TASK ==========")
    print(result["task"])

    print("\n========== RESPONSE ==========")
    print(result["response"])