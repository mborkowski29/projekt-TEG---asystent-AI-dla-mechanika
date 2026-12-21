
from ai.workflow import graph

# Numer bieżącej rozmowy.
conversation_number = 1

print("Asystent AI dla mechanika")
print("Wpisz 'nowa diagnoza', aby rozpocząć nową rozmowę.")
print("Wpisz 'koniec', aby zakończyć program.\n")

while True:
    human_message = input("Ty: ")
    command = human_message.lower().strip()

    if command == "koniec":
        print("Zakończono rozmowę.")
        break

    # Rozpoczęcie nowej rozmowy bez usuwania poprzedniej historii.
    if command == "nowa diagnoza":
        conversation_number += 1
        print(f"\nRozpoczęto nową diagnozę (rozmowa {conversation_number}).\n")
        continue

    # Identyfikator aktualnej rozmowy.
    config = {
        "configurable": {
            "thread_id": f"rozmowa_{conversation_number}"
        }
    }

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
