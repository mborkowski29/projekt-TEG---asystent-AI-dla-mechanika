
import re

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model="gpt-5.4-mini"
)


summarizer_prompt = """
Jesteś asystentem AI specjalizującym się w diagnostyce samochodowej.

Przygotuj końcową odpowiedź dla użytkownika na podstawie:
- pytania użytkownika,
- wstępnej diagnozy,
- danych z baz diagnostycznych,
- przefiltrowanych wyników wyszukiwania internetowego,
- końcowych analiz GPT i Claude.

ZASADY DIAGNOSTYCZNE:

- Traktuj wstępną diagnozę jako hipotezę.
- Dane diagnostyczne są ważniejsze niż opinie modeli.
- Nie przedstawiaj przypuszczeń jako potwierdzonych usterek.
- Rozdzielaj fakty, prawdopodobne przyczyny i hipotezy.
- Nie zalecaj wymiany części bez potwierdzenia usterki.
- Nie wymyślaj informacji technicznych.
- Nie podawaj nieuzasadnionych kosztów ani prawdopodobieństw.
- Wskaż, jakich informacji brakuje do postawienia diagnozy.
- Zaproponuj bezpieczne kroki diagnostyczne w odpowiedniej kolejności.

RODZAJ SILNIKA:

- Nie przenoś usterek, procedur diagnostycznych ani metod naprawy
  między silnikami benzynowymi i Diesla.
- Źródła dotyczące innego rodzaju paliwa nie mogą potwierdzać diagnozy.
- Źródła mieszane traktuj jako niepotwierdzone.
- Źródła ogólne mogą służyć do wyjaśniania ogólnych kodów OBD-II,
  ale nie potwierdzają konkretnej awarii danego silnika.
- Jeśli źródła dotyczące konkretnego silnika są niewystarczające,
  wyraźnie to zaznacz.

ŹRÓDŁA:

- Wykorzystuj wyłącznie informacje z przekazanych danych.
- Nie wymyślaj adresów URL.
- Nie korzystaj ze źródeł oznaczonych jako odrzucone.
- Nie traktuj zgodności dwóch modeli jako dowodu poprawności diagnozy.
- Wskazuj ograniczenia dostępnych materiałów.

FORMAT ODPOWIEDZI:

1. Znaczenie kodu błędu i objawów.
2. Co potwierdzają dostępne dane.
3. Możliwe przyczyny, od najbardziej uzasadnionych.
4. Zalecana kolejność diagnostyki.
5. Czy można bezpiecznie jeździć.
6. Podsumowanie.

Komunikuj się po polsku.
Pisz zrozumiale, konkretnie i bez niepotrzebnego powtarzania informacji.
Nie twórz samodzielnej listy adresów URL. Program dołączy źródła.
"""



def extract_sources(retrieved_data: str) -> list[str]:
    """
    Pobiera adresy URL ze źródeł dopasowanych i ogólnych.

    Pomija źródła mieszane i niepotwierdzone.
    """
    allowed_sections = re.findall(
        r"(?:ŹRÓDŁA DOPASOWANE|ŹRÓDŁA OGÓLNE):\s*"
        r"(.*?)(?=\nŹRÓDŁA|\Z)",
        retrieved_data,
        re.DOTALL,
    )

    allowed_data = "\n".join(allowed_sections)

    urls = re.findall(
        r"URL:\s*(https?://[^\s<>]+)",
        allowed_data,
        re.IGNORECASE,
    )

    unique_urls = []

    for url in urls:
        clean_url = url.rstrip(".,;:)]}")

        if clean_url not in unique_urls:
            unique_urls.append(clean_url)

    return unique_urls

def select_conversation_model(
    gpt_revision: str,
    claude_revision: str
) -> str:
    """
    Wybiera model do dalszej rozmowy na podstawie jakości analiz.
    """

    selection_prompt = """
Jesteś niezależnym oceniającym odpowiedzi modeli AI.

Porównaj analizę GPT i Claude pod względem:
- poprawności technicznej,
- zgodności z dostępnymi informacjami,
- jakości uzasadnienia,
- bezpieczeństwa zaleceń,
- przydatności dla użytkownika.

Wybierz model, który lepiej poradził sobie z diagnozą.

Jeśli jakość analiz jest podobna, wybierz GPT jako model domyślny.

Odpowiedz wyłącznie jednym słowem:
gpt albo claude.
"""

    messages = [
        SystemMessage(content=selection_prompt),
        HumanMessage(
            content=f"""
Analiza GPT:
{gpt_revision}

Analiza Claude:
{claude_revision}
"""
        ),
    ]

    response = model.invoke(messages)

    selected_model = response.content.strip().lower()

    if selected_model not in {"gpt", "claude"}:
        selected_model = "gpt"

    return selected_model

def run_summarizer(
    human_message: str,
    initial_diagnosis: str,
    retrieved_data: str,
    gpt_revision: str,
    claude_revision: str
) -> tuple[str, str]:
    """
    Przygotowuje końcową odpowiedź na podstawie danych diagnostycznych
    i analiz dwóch modeli AI.
    """

    context = f"""
Pytanie użytkownika:
{human_message}

Wstępna diagnoza:
{initial_diagnosis}

Przefiltrowane dane diagnostyczne:
{retrieved_data}

Końcowa analiza GPT:
{gpt_revision}

Końcowa analiza Claude:
{claude_revision}
"""

    messages = [
        SystemMessage(summarizer_prompt),
        HumanMessage(context),
    ]

    response = model.invoke(messages)

    print(model.model_name)
    print(response.usage_metadata)

    # Program samodzielnie pobiera źródła z dozwolonych kategorii.
    sources = extract_sources(retrieved_data)

    print("\n========== ŹRÓDŁA PRZEKAZANE DO SUMMARIZERA ==========\n")
    print(sources)

    response_content = response.content.strip()

    # Dołączenie źródeł bez polegania na odpowiedzi modelu.
    if sources:
        response_content += "\n\n## Źródła przekazane do analizy\n"

        for index, url in enumerate(sources, start=1):
            response_content += f"{index}. {url}\n"

    # Wybór modelu do dalszej rozmowy.
    selected_model = select_conversation_model(
        gpt_revision,
        claude_revision
    )

    print("\n========== WYBRANY MODEL DO DALSZEJ ROZMOWY ==========\n")
    print(selected_model)

    return response_content, selected_model
