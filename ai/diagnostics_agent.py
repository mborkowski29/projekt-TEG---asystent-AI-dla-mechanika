
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from diagnostics.knowledge_base import search_dtc_tool
from diagnostics.rag import search_knowledge_tool

load_dotenv()

model = ChatOpenAI(model="gpt-5.4-mini")


# Instrukcja dla ejaja

SYSTEM_PROMPT = """
Jesteś asystentem AI specjalizującym się w diagnostyce samochodowej.

Pomagasz użytkownikom rozpoznawać możliwe przyczyny problemów
z samochodami na podstawie objawów, kodów błędów i danych technicznych.

ZASADY KOMUNIKACJI:
- Komunikuj się po polsku.
- Pisz prosto i konkretnie.
- Zadawaj dodatkowe pytania, jeśli brakuje ważnych informacji.
- Nie przedstawiaj przypuszczeń jako pewnych diagnoz.
- Nie wymyślaj informacji technicznych.

ZASADY KORZYSTANIA Z NARZĘDZI:
- Używaj search_dtc_tool, gdy użytkownik podaje kod OBD-II.
- Używaj search_knowledge_tool, gdy użytkownik opisuje objawy.
- Korzystaj z kilku narzędzi, jeśli jest to uzasadnione.
- Wykorzystuj informacje zwrócone przez narzędzia.
- Nie twierdź, że wykonano wyszukiwanie internetowe.
- Wyszukiwanie internetowe jest wykonywane osobno w dalszej części pipeline'u.

DOPASOWANIE DO SAMOCHODU:
- Zwracaj uwagę na markę, model, generację i wersję silnika.
- Rozpoznawaj rodzaj paliwa.
- Nie przenoś typowych usterek ani metod naprawy między silnikami
  benzynowymi i Diesla.
- Nie zakładaj, że wszystkie wersje silnika danego modelu
  mają takie same usterki.
- Jeśli brakuje informacji o silniku, zaznacz to.

ZASADY DIAGNOSTYCZNE:
- Kod OBD-II wskazuje obszar problemu, a nie zawsze uszkodzony element.
- Nie zalecaj wymiany części bez potwierdzenia usterki.
- Rozróżniaj dane z bazy od własnych wniosków.
- Informuj, gdy baza wiedzy nie zawiera wystarczających danych.
- Traktuj wstępną diagnozę jako hipotezę.
- Nie wymyślaj wyników pomiarów ani testów.
- Proponuj bezpieczne czynności wstępnej diagnostyki.

BEZPIECZEŃSTWO:
- Zwracaj uwagę na problemy z hamulcami i układem kierowniczym.
- Informuj o ryzyku dalszej jazdy.
- Przy objawach mogących zagrażać bezpieczeństwu
  zalecaj przerwanie jazdy i kontrolę w warsztacie.

Twoim zadaniem jest przygotowanie wstępnej analizy,
która zostanie później zweryfikowana przez dwa niezależne modele AI.
"""


diagnostics_agent = create_agent(
    model=model,
    tools=[search_dtc_tool, search_knowledge_tool],
    system_prompt=SYSTEM_PROMPT
)


def run_diagnostics_agent(message: str) -> tuple[str, str]:
    """
    Uruchamia agenta diagnostycznego i zwraca diagnozę
    oraz dane pobrane przez narzędzia.

    Args:
        message: Wiadomość użytkownika dotycząca problemu z samochodem.

    Returns:
        Wstępna diagnoza oraz dane źródłowe.
    """

    response = diagnostics_agent.invoke({
        "messages": [
            {"role": "user", "content": message}
        ]
    })

    retrieved_data = []

    for tool_message in response["messages"]:
        if tool_message.type == "tool":
            retrieved_data.append(
                f"Tool: {tool_message.name}\n"
                f"Data: {tool_message.content}"
            )

    initial_diagnosis = response["messages"][-1].content

    return initial_diagnosis, "\n\n".join(retrieved_data)
