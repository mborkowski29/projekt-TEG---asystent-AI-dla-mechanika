from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from typing import Literal

load_dotenv()

model = ChatOpenAI(model="gpt-5.4-mini")


class Task(BaseModel):
    task: Literal["vin", "diagnostics", "other"]

orchestrator = model.with_structured_output(Task)

#- vin: user wants to identify the car or check its history (to narazie tutaj zostawie)
system_message ="""
You are an orchestrator of an AI automotive assistant.
Your task is to classify user's message to one of three categories:
- vin: user wants to decode a VIN or identify basic vehicle information
- diagnostics: user has a problem with his car and needs help
- other: message is not related with diagnostics or vin

Do not solve the problem, your task is to classify.

Examples:
- "I want to get to know about my car's history" - vin
- "My engine makes weird noises" - diagnostics
- "I don't know the version of my car" - vin
- "Place to park need PJATK" - other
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