from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from vin.vin_decoder import decode_vin_tool
from langchain_core.messages import BaseMessage, HumanMessage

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
    - Korzystać z narzędzia decode_vin_tool przy pierwszym dekodowaniu VIN lub gdy brakuje wymaganych danych.
    - Jeśli informacja znajduje się już we wcześniejszej odpowiedzi, odpowiedzieć bez ponownego wywoływania narzędzia.
    - Pytania o wcześniej podany rocznik, pojemność silnika lub liczbę cylindrów nie wymagają ponownego dekodowania.
    - Przedstawiać użytkownikowi uzyskane informacje w czytelny sposób.
    - Nie wymyślać danych, których nie zwróciło narzędzie.
    - Uwzględniać historię bieżącej rozmowy.
    - Korzystać z wcześniej rozkodowanych danych pojazdu.
    - Nie wywoływać ponownie narzędzia, jeśli odpowiedź wynika z wcześniej uzyskanych danych.
    - Jeśli użytkownik poda nowy VIN, rozkodować go za pomocą narzędzia.
    - Jeśli w historii brakuje potrzebnych danych, ponownie użyć narzędzia dla właściwego VIN.
    - Prosić o numer VIN, jeśli użytkownik nie podał go w bieżącej ani wcześniejszych wiadomościach.
    - W przypadku błędu dekodowania przekazuj komunikat narzędzia bez dodawania niepotwierdzonych informacji.
    - Nie licz samodzielnie znaków numeru VIN.
    - Nie podawaj rzeczywistej długości VIN, jeśli narzędzie nie zwróciło takiej informacji.
    - Walidację długości i znaków pozostaw narzędziu.
    Odpowiadaj w języku polskim.
    """,
)


def run_vin_agent(message: str | list[BaseMessage]) -> str:
    """
    Uruchamia agenta VIN na podstawie pojedynczej wiadomości lub historii rozmowy.
    """
    if isinstance(message, str):
        messages = [HumanMessage(content=message)]
    else:
        messages = message

    response = vin_agent.invoke(
        {"messages": messages}
    )
    return str(response["messages"][-1].text)
