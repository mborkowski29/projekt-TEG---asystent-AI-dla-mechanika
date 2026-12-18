<<<<<<< HEAD
=======
from ai.orchestrator import classify_message
from ai.other import run_other
from ai.diagnostics_pipeline import run_diagnostics_pipeline
>>>>>>> origin/main

from ai.orchestrator import classify_message
from vin.vin_handler import handle_vin


human_message = input("Wpisz wiadomość: ")

task = classify_message(human_message)

<<<<<<< HEAD
print(f"Rozpoznana kategoria: {task}")

if task == "vin":
    handle_vin(human_message)

elif task == "diagnostics":
    print("Moduł diagnostyki zostanie dodany.")

else:
    print("Nie rozpoznano kategorii zapytania.")
=======
print(task)

if task == "other":
    response = run_other(human_message)
    print(response)

elif task == "diagnostics":
    response = run_diagnostics_pipeline(human_message)
    print(response)

    
>>>>>>> origin/main
