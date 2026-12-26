from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from vin.vin_decoder import decode_vin_tool


model = ChatOpenAI(
    model="gpt-6-luna",
    reasoning_effort="none"
)


# agenta wyposażony w narzędzie dekodowania VINu
vin_agent = create_agent(
    model=model,
    tools=[decode_vin_tool],
    system_prompt="""
    Jesteś asystentem AI pomagającym w identyfikacji pojazdów.

    Twoim zadaniem jest:
    - Rozpoznawać numery VIN podawane przez użytkownika.
    - Korzystać z narzędzia decode_vin_tool, aby pobrać informacje o pojeździe.
    - Przedstawiać użytkownikowi uzyskane informacje w czytelny sposób.
    - Jeśli użytkownik nie poda numeru VIN, poprosić go o jego podanie.
    - Nie wymyślać danych, których nie zwróciło narzędzie.

    Odpowiadaj w języku polskim.
    """,
)


def run_vin_agent(message: str) -> str:
    """
    Uruchamia agenta VIN i zwraca jego odpowiedź.

    Args:
        message: Wiadomość użytkownika zawierająca pytanie o pojazd.

    Returns:
        Odpowiedź agenta dotycząca pojazdu.
    """

    response = vin_agent.invoke(
        {"messages": [{"role": "user", "content": message}]}
    )

    return str(response["messages"][-1].text)
