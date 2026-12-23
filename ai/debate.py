
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()


gpt_model = ChatOpenAI(
    model="gpt-5.4-mini",
    temperature=0.0
)

claude_model = ChatOpenAI(
    model="anthropic/claude-haiku-5.5",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.0,
    max_tokens=1024,
    extra_body={
        "reasoning": {
            "enabled": False
        }
    }
)


initial_analysis_prompt = """
Jesteś niezależnym ekspertem diagnostyki samochodowej.

Otrzymasz pytanie użytkownika, wstępną diagnozę i dane diagnostyczne.

Twoim zadaniem jest:
- ocenić wstępną diagnozę,
- wskazać informacje potwierdzone przez dane,
- wskazać możliwe przyczyny usterki,
- określić, jakich informacji brakuje,
- zaproponować bezpieczne czynności diagnostyczne.

ZASADY:

1. Wstępna diagnoza jest hipotezą, a nie potwierdzonym faktem.
2. Korzystaj wyłącznie z przekazanych danych.
3. Nie wymyślaj informacji technicznych.
4. Nie traktuj kodu błędu jako dowodu uszkodzenia konkretnej części.
5. Nie przenoś usterek ani metod naprawy między silnikami benzynowymi i Diesla.
6. Nie wykorzystuj źródeł odrzuconych.
7. Źródła mieszane traktuj jako niepotwierdzone.
8. Źródła ogólne mogą wyjaśniać kody OBD-II, ale nie potwierdzają
   awarii konkretnego silnika.
9. Preferuj źródła dotyczące dokładnego modelu i silnika.
10. Nie traktuj popularności źródła ani wyniku wyszukiwarki
    jako dowodu jego wiarygodności.
11. Jeśli źródła nie potwierdzają przyczyny, przedstaw ją jako hipotezę.
12. Nie zakładaj, że dwie podobne odpowiedzi oznaczają poprawną diagnozę.

Odpowiadaj w języku użytkownika.
Używaj krótkich punktów.
Maksymalnie 150 słów.
Nie podawaj nieuzasadnionych kosztów ani prawdopodobieństw.
"""


peer_review_prompt = """
Jesteś niezależnym ekspertem kontrolującym diagnozę samochodową.

Otrzymasz dane diagnostyczne oraz analizę innego modelu AI.

Sprawdź:
- czy wnioski wynikają z dostępnych danych,
- czy model prawidłowo rozpoznał rodzaj silnika,
- czy nie wykorzystał źródeł dotyczących innego paliwa,
- czy nie pomylił faktów z hipotezami,
- czy nie zalecił wymiany części bez potwierdzenia usterki,
- czy proponowane czynności diagnostyczne są bezpieczne,
- jakich istotnych informacji brakuje.

Nie zgadzaj się automatycznie z drugim modelem.
Nie krytykuj poprawnych wniosków bez powodu.
Nie wymyślaj informacji technicznych.
Nie wykorzystuj źródeł odrzuconych ani mieszanych jako potwierdzenia.

Odpowiadaj w języku użytkownika.
Używaj krótkich punktów.
Maksymalnie 100 słów.
"""


revision_prompt = """
Jesteś ekspertem przygotowującym poprawioną diagnozę samochodową.

Otrzymasz:
- pierwotne dane diagnostyczne,
- swoją pierwszą analizę,
- ocenę drugiego modelu.

Twoim zadaniem jest:
- ponownie ocenić pierwotną analizę,
- poprawić wykryte błędy,
- uwzględnić uzasadnioną krytykę,
- odrzucić nieuzasadnione sugestie,
- zachować poprawne wnioski,
- wyraźnie rozdzielić fakty i hipotezy,
- zaproponować bezpieczne czynności diagnostyczne.

ZASADY:

- Nie wymyślaj informacji technicznych.
- Nie przenoś usterek między silnikami benzynowymi i Diesla.
- Nie traktuj źródeł mieszanych jako potwierdzenia.
- Nie wykorzystuj źródeł odrzuconych.
- Nie traktuj zgodności modeli jako dowodu poprawności.
- Jeśli brakuje dowodów, jasno zaznacz niepewność.
- Nie zalecaj wymiany części bez potwierdzenia usterki.

Odpowiadaj w języku użytkownika.
Używaj krótkich punktów.
Maksymalnie 150 słów.
"""


def get_response(model, system_message, human_message):
    """Uruchamia pojedynczy model AI i zwraca odpowiedź oraz zużycie tokenów."""

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=human_message),
    ]

    response = model.invoke(messages)

    usage = response.usage_metadata or {}

    token_usage = {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0)
    }

    print(model.model_name)
    print(token_usage)

    return {
        "content": response.content,
        "usage": token_usage
    }


def get_parallel_responses(
    system_message,
    gpt_context,
    claude_context
):
    """Uruchamia GPT i Claude równolegle."""

    parallel = RunnableParallel(
        gpt=RunnableLambda(
            lambda context: get_response(
                gpt_model,
                system_message,
                context["gpt"]
            )
        ),
        claude=RunnableLambda(
            lambda context: get_response(
                claude_model,
                system_message,
                context["claude"]
            )
        )
    )

    responses = parallel.invoke({
        "gpt": gpt_context,
        "claude": claude_context
    })

    return (
        responses["gpt"]["content"],
        responses["claude"]["content"],
        {
            "gpt": responses["gpt"]["usage"],
            "claude": responses["claude"]["usage"]
        }
    )



def run_debate(
    human_message,
    initial_diagnosis,
    retrieved_data
):
    """
    Uruchamia trzy rundy debaty GPT i Claude.

    Zwraca analizy, recenzje, końcowe rewizje obu modeli
    oraz łączne zużycie tokenów przez każdy model.
    """

    context = f"""
Pytanie użytkownika:
{human_message}

Wstępna diagnoza:
{initial_diagnosis}

Przefiltrowane dane diagnostyczne:
{retrieved_data}
"""

    # Runda 1 - niezależna analiza.
    gpt_analysis, claude_analysis, usage_round_1 = get_parallel_responses(
        initial_analysis_prompt,
        context,
        context
    )

    # Runda 2 - wzajemna ocena analiz.
    gpt_review_context = f"""
{context}

Pierwsza analiza Claude:
{claude_analysis}
"""

    claude_review_context = f"""
{context}

Pierwsza analiza GPT:
{gpt_analysis}
"""

    gpt_review, claude_review, usage_round_2 = get_parallel_responses(
        peer_review_prompt,
        gpt_review_context,
        claude_review_context
    )

    # Runda 3 - poprawienie własnych analiz.
    gpt_revision_context = f"""
{context}

Twoja pierwsza analiza:
{gpt_analysis}

Recenzja Claude:
{claude_review}
"""

    claude_revision_context = f"""
{context}

Twoja pierwsza analiza:
{claude_analysis}

Recenzja GPT:
{gpt_review}
"""

    gpt_revision, claude_revision, usage_round_3 = get_parallel_responses(
        revision_prompt,
        gpt_revision_context,
        claude_revision_context
    )

    # Podsumowanie zużycia tokenów podczas trzech rund debaty.
    token_usage = {}

    for model_name in ["gpt", "claude"]:
        token_usage[model_name] = {}

        for token_type in [
            "input_tokens",
            "output_tokens",
            "total_tokens"
        ]:
            token_usage[model_name][token_type] = sum(
                usage_round[model_name][token_type]
                for usage_round in [
                    usage_round_1,
                    usage_round_2,
                    usage_round_3
                ]
            )

    print("\n========== ZUŻYCIE TOKENÓW DEBATY ==========\n")
    print(token_usage)

    return (
        gpt_analysis,
        claude_analysis,
        gpt_review,
        claude_review,
        gpt_revision,
        claude_revision,
        token_usage
    )


def run_selected_model(selected_model: str, messages: list):
    """
    Uruchamia wybrany model AI do dalszej rozmowy z użytkownikiem.
    Wykorzystuje historię wcześniejszej rozmowy.
    """

    models = {
        "gpt": gpt_model,
        "claude": claude_model
    }

    model = models.get(selected_model)

    if model is None:
        raise ValueError("Nieznany model wybrany do dalszej rozmowy.")

    system_prompt = """
Jesteś asystentem diagnostyki samochodowej.

Kontynuujesz rozmowę z użytkownikiem na podstawie wcześniejszej
diagnozy i historii rozmowy.

ZASADY:
- Uwzględniaj wcześniejsze wiadomości użytkownika i swoje odpowiedzi.
- Nie rozpoczynaj ponownie całej debaty diagnostycznej.
- Nie wymyślaj informacji technicznych.
- Rozróżniaj fakty od hipotez.
- Nie zalecaj wymiany części bez potwierdzenia usterki.
- Jeśli brakuje informacji, zadaj użytkownikowi pytanie.
- Udzielaj konkretnych i zrozumiałych odpowiedzi.
- Odpowiadaj w języku użytkownika.
"""

    conversation = [
        SystemMessage(content=system_prompt),
        *messages
    ]

    response = model.invoke(conversation)

    print("\n========== DALSZA ROZMOWA ==========\n")
    print(f"Wybrany model: {selected_model}")
    print(response.usage_metadata)

    return response.content