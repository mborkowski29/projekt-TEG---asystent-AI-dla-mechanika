from ai.workflow import graph

# Identyfikator bieżącej rozmowy.
config = {
    "configurable": {
        "thread_id": "rozmowa_1"
    }
}

print("Asystent AI dla mechanika")
print("Wpisz 'koniec', aby zakończyć rozmowę.\n")

while True:
    human_message = input("Ty: ")

    if human_message.lower().strip() == "koniec":
        print("Zakończono rozmowę.")
        break

    result = graph.invoke(
        {
            "human_message": human_message,
            "messages": [
                {"role": "user", "content": human_message}
            ]
        },
        config=config
    )

    print(f"\nAsystent: {result['response']}\n")
