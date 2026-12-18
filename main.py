from ai.workflow import graph

human_message = input("Wpisz wiadomość: ")

result = graph.invoke({"human_message": human_message})

print(result["task"])
print(result["response"])