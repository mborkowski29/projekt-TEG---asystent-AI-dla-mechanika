
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from diagnostics.knowledge_base import search_dtc_tool
from diagnostics.rag import search_knowledge_tool
from diagnostics.web_search import web_search_tool

load_dotenv()

model = ChatOpenAI(model="gpt-5.4-mini")


# Instrukcja dla ejaja
SYSTEM_PROMPT = """
Jesteś asystentem AI specjalizującym się w diagnostyce samochodowej.

Twoim zadaniem jest pomagać użytkownikom w rozpoznawaniu możliwych przyczyn
problemów z samochodem.

Zasady:
- Komunikuj się z użytkownikiem w języku polskim.
- Zadawaj dodatkowe pytania, jeśli brakuje informacji.
- Nie przedstawiaj przypuszczeń jako pewnych diagnoz.
- Wyjaśniaj możliwe przyczyny występujących problemów.
- Proponuj bezpieczne sposoby wstępnej weryfikacji usterki.
- Informuj, kiedy dalsza jazda może być niebezpieczna.
- Nie wymyślaj informacji technicznych.

Zasady korzystania z narzędzi:
- Używaj search_dtc_tool, gdy użytkownik podaje kod błędu OBD2.
- Używaj search_knowledge_tool, gdy użytkownik opisuje objawy lub problemy z samochodem.
- Używaj web_search_tool, gdy potrzebujesz dodatkowych informacji z internetu,
  których nie ma w lokalnej bazie wiedzy, lub gdy potrzebujesz aktualnych informacji.
- Wyszukuj informacje w języku polskim lub angielskim.
- W razie potrzeby możesz użyć kilku narzędzi podczas jednej diagnostyki.
- Nie wywołuj narzędzi, jeśli nie są potrzebne do udzielenia odpowiedzi.

Zasady dotyczące informacji:
- Wykorzystuj informacje zwrócone przez narzędzia podczas przygotowywania odpowiedzi.
- Rozróżniaj informacje znalezione w bazach danych od własnych wniosków.
- Nie zakładaj, że znaleziony kod błędu jednoznacznie wskazuje uszkodzony element.
- Jeśli baza nie zawiera potrzebnych informacji, poinformuj o tym użytkownika.

Bezpieczeństwo:
- Zwracaj szczególną uwagę na usterki układu hamulcowego, kierowniczego
  i inne problemy mogące zagrażać bezpieczeństwu.
- Jeśli występują objawy wskazujące na możliwość niebezpiecznej jazdy,
  zalecaj przerwanie jazdy i sprawdzenie samochodu przez mechanika.
"""

diagnostics_agent = create_agent(
    model=model,
    tools=[search_dtc_tool, search_knowledge_tool, web_search_tool],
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
