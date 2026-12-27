from ai.vin_agent import run_vin_agent
from langchain_core.messages import BaseMessage

def handle_vin(human_message: str | list[BaseMessage]) -> str:
    """
    Obsługuje zapytania VIN z uwzględnieniem historii rozmowy.
    """

    return run_vin_agent(human_message)