
from ai.orchestrator import classify_message
from vin.vin_handler import handle_vin


human_message = input("Wpisz wiadomość: ")

task = classify_message(human_message)

print(f"Rozpoznana kategoria: {task}")

if task == "vin":
    handle_vin(human_message)

elif task == "diagnostics":
    print("Moduł diagnostyki zostanie dodany.")

else:
    print("Nie rozpoznano kategorii zapytania.")
