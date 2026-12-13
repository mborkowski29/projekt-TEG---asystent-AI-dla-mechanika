from ai.orchestrator import classify_message
from ai.other import run_other

human_message = input("Enter your message: ")

task = classify_message(human_message)

print(task)

if task == "other":
    response = run_other(human_message)
    print(response)