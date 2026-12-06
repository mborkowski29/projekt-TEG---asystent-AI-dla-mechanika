from ai.orchestrator import classify_message

human_message = input("Enter your message: ")

task = classify_message(human_message)

print(task)