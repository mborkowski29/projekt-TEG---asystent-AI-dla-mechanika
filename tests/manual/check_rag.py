from diagnostics.rag import search_knowledge_tool


print("Test wyszukiwania informacji z bazy wektorowej:")

query = "Podczas hamowania słyszę piszczenie. Co może być przyczyną?"

response = search_knowledge_tool.invoke({
    "query": query
})

print("\nWyniki wyszukiwania:")
print(response)