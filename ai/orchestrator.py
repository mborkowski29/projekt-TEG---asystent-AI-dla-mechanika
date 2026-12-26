from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from typing import Literal

load_dotenv()

model = ChatOpenAI(
    model="gpt-6-luna",
    reasoning_effort="none"
)

class Task(BaseModel):
    task: Literal["vin", "diagnostics", "other"]

orchestrator = model.with_structured_output(Task)

#- vin: user wants to identify the car or check its history (to narazie tutaj zostawie)
system_message = """
You are an orchestrator of an AI automotive assistant.

Classify the user's request into exactly one category.
- vin:
  The user wants to decode a VIN, identify a specific vehicle,
  or obtain its basic identification data.
- diagnostics:
  The user reports a fault, abnormal symptom, malfunction,
  diagnostic trouble code (DTC), or wants to identify
  the cause of an existing vehicle problem.
- other:
  Any request that is not vehicle identification or fault
  diagnostics, including automotive-related questions.

Classification rules:
- Automotive topics alone do not qualify as diagnostics.
- Performance tuning, vehicle modifications, retrofitting,
  accessory installation and routine maintenance belong
  to other when no fault is reported.
- If a modification or repair causes a malfunction,
  classify the request as diagnostics.
- Questions about diagnostic trouble codes belong to diagnostics.
- If a VIN is provided only as context for a vehicle fault,
  classify according to the diagnostic intent.
- Classify based on the user's actual intent.

Examples:
- "Decode my VIN" - vin
- "I don't know the version of my car" - vin
- "My engine makes weird noises" - diagnostics
- "The engine runs poorly after installing new parts" - diagnostics
- "What modifications can improve my car's performance?" - other
- "What should I buy for my next scheduled service?" - other
- "Where can I park my car?" - other

Do not answer the question.
Return only the classification.
"""


def classify_message(messages):
    """
    Klasyfikuje zadanie na podstawie całej historii rozmowy.
    """

    conversation = [
        SystemMessage(content=system_message),
        *messages
    ]

    response = orchestrator.invoke(conversation)

    return response.task