
import re

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI(
    model="gpt-5.4-mini",
    temperature=0.0
)

MODEL_PRICES = {
    "gpt": {
        "input": 0.75,
        "output": 4.50
    },
    "claude": {
        "input": 0.10,
        "output": 0.50
    }
}

def calculate_model_cost(token_usage: dict) -> dict:
    """
    Oblicza szacunkowy koszt użycia modeli GPT i Claude.

    Koszt obliczany jest na podstawie liczby tokenów
    wejściowych i wyjściowych.
    """

    costs = {}

    for model_name in ["gpt", "claude"]:
        input_tokens = token_usage[model_name]["input_tokens"]
        output_tokens = token_usage[model_name]["output_tokens"]

        input_cost = (
            input_tokens / 1_000_000
        ) * MODEL_PRICES[model_name]["input"]

        output_cost = (
            output_tokens / 1_000_000
        ) * MODEL_PRICES[model_name]["output"]

        costs[model_name] = {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": input_cost + output_cost
        }

    return costs

class SummarizerResult(BaseModel):
    """Struktura końcowej odpowiedzi i wyboru modelu."""

    final_response: str = Field(
        description="Końcowa diagnoza samochodu dla użytkownika."
    )

    selected_model: str = Field(
        description="Model wybrany do dalszej rozmowy: gpt albo claude."
    )

summarizer_model = model.with_structured_output(
    SummarizerResult,
    include_raw=True
)


summarizer_prompt = """
Jesteś asystentem AI specjalizującym się w diagnostyce samochodowej.

Przygotuj końcową odpowiedź dla użytkownika na podstawie:
- pytania użytkownika,
- wstępnej diagnozy,
- danych z baz diagnostycznych,
- przefiltrowanych wyników wyszukiwania internetowego,
- końcowych analiz GPT i Claude.

Twoim zadaniem jest przedstawienie rzetelnej analizy problemu
i wskazanie użytkownikowi kolejnych kroków diagnostycznych.

ZASADY DIAGNOSTYCZNE:

- Traktuj wstępną diagnozę jako hipotezę.
- Dane diagnostyczne są ważniejsze niż opinie modeli.
- Nie przedstawiaj przypuszczeń jako potwierdzonych usterek.
- Rozdzielaj fakty, prawdopodobne przyczyny i hipotezy.
- Nie zalecaj wymiany części bez potwierdzenia usterki.
- Nie wymyślaj informacji technicznych.
- Nie podawaj nieuzasadnionych kosztów ani prawdopodobieństw.
- Wskaż, jakich informacji brakuje do zawężenia diagnozy.
- Uwzględnij wcześniejsze naprawy i ich wyniki, jeśli zostały podane.
- Nie proponuj ponownie wykonanych już czynności bez uzasadnienia.
- Zaproponuj bezpieczne kroki diagnostyczne w odpowiedniej kolejności.

ANALIZA KODÓW DTC I OBJAWÓW:

- Analizuj kody błędów razem z opisanymi objawami.
- Uwzględniaj zależności między poszczególnymi kodami DTC.
- Kod błędu wskazuje obszar problemu, ale nie zawsze konkretną
  uszkodzoną część.
- Nie zakładaj, że wszystkie objawy mają jedną przyczynę.
- Jeśli dostępne dane nie pozwalają połączyć kodów z objawami,
  wyraźnie to zaznacz.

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

1. Znaczenie kodów błędów i objawów
   Wyjaśnij, co oznaczają podane kody DTC i jak mogą wiązać się
   z opisanymi objawami.

2. Potwierdzone informacje
   Przedstaw fakty wynikające z danych diagnostycznych i źródeł.
   Nie umieszczaj tutaj niepotwierdzonych przypuszczeń.

3. Możliwe przyczyny
   Przedstaw hipotezy uporządkowane według zgodności z dostępnymi
   informacjami. Wyjaśnij, co przemawia za każdą z nich.

4. Brakujące informacje
   Wskaż, jakich danych brakuje.
   Zadaj konkretne pytania, które pomogą zawęzić diagnozę.
   Nie pytaj ponownie o informacje już podane przez użytkownika.

5. Zalecana kolejność diagnostyki
   Przedstaw kolejne kroki od najprostszych i bezpiecznych
   do bardziej zaawansowanych.
   Wyjaśnij, co należy sprawdzić i jaki wynik może pomóc
   potwierdzić lub wykluczyć daną hipotezę.
   Nie wymyślaj wartości pomiarowych ani wyników testów.

6. Bezpieczeństwo dalszej jazdy
   Oceń, czy opisane objawy mogą zagrażać bezpieczeństwu.
   Jeśli dostępne informacje nie pozwalają ocenić ryzyka,
   wyraźnie to zaznacz.
   Przy poważnych objawach zalecaj przerwanie jazdy
   i kontrolę w warsztacie.

7. Podsumowanie
   Krótko przedstaw aktualny stan diagnozy i najważniejszy
   następny krok.

Komunikuj się po polsku.
Pisz zrozumiale, konkretnie i bez niepotrzebnego powtarzania informacji.
Nie twórz samodzielnej listy adresów URL. Program dołączy źródła.

WYBÓR MODELU DO DALSZEJ ROZMOWY:

Po przygotowaniu końcowej diagnozy wybierz model, który powinien
kontynuować rozmowę z użytkownikiem.

Porównaj GPT i Claude pod względem:
- poprawności technicznej,
- zgodności z dostępnymi danymi,
- jakości uzasadnienia,
- bezpieczeństwa zaleceń,
- przydatności dla użytkownika.

Uwzględnij również koszty obu modeli przekazane przez program.

ZASADY WYBORU:
- Jeśli jakość diagnoz jest podobna, wybierz tańszy model.
- Jeśli droższy model zapewnia wyraźnie lepszą jakość, możesz go wybrać.
- Nie wybieraj modelu wyłącznie na podstawie niższego kosztu.
- Nie traktuj zgodności modeli jako dowodu poprawności diagnozy.

W polu selected_model zwróć wyłącznie:
gpt albo claude.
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



def run_summarizer(
    human_message: str,
    initial_diagnosis: str,
    retrieved_data: str,
    gpt_revision: str,
    claude_revision: str,
    token_usage: dict
) -> tuple[str, str]:
    """
    Przygotowuje końcową diagnozę i wybiera model do dalszej rozmowy
    na podstawie jakości analiz oraz kosztów debaty.
    """

    # Obliczenie kosztów trzech rund debaty.
    costs = calculate_model_cost(token_usage)

    print("\n========== ZUŻYCIE TOKENÓW DEBATY ==========\n")
    print(token_usage)

    print("\n========== SZACUNKOWE KOSZTY DEBATY ==========\n")
    print(costs)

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

Zużycie tokenów:
{token_usage}

Szacunkowe koszty debaty w USD:
{costs}
"""

    messages = [
        SystemMessage(content=summarizer_prompt),
        HumanMessage(content=context),
    ]

    # Jedno wywołanie GPT tworzy diagnozę i wybiera model.
    result = summarizer_model.invoke(messages)

    response = result["parsed"]
    raw_response = result["raw"]

    print("\n========== ZUŻYCIE TOKENÓW SUMMARIZERA ==========\n")
    print(raw_response.usage_metadata)

    if response is None:
        raise ValueError("Summarizer nie zwrócił poprawnej odpowiedzi.")

    # Program samodzielnie pobiera źródła z dozwolonych kategorii.
    sources = extract_sources(retrieved_data)

    print("\n========== ŹRÓDŁA PRZEKAZANE DO SUMMARIZERA ==========\n")
    print(sources)

    response_content = response.final_response.strip()

    # Dołączenie źródeł bez polegania na odpowiedzi modelu.
    if sources:
        response_content += "\n\n## Źródła przekazane do analizy\n"

        for index, url in enumerate(sources, start=1):
            response_content += f"{index}. {url}\n"

    selected_model = response.selected_model.strip().lower()

    # Zabezpieczenie przed nieprawidłowym wyborem modelu.
    if selected_model not in {"gpt", "claude"}:
        selected_model = "gpt"

    print("\n========== WYBRANY MODEL DO DALSZEJ ROZMOWY ==========\n")
    print(selected_model)

    return response_content, selected_model