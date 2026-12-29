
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
Twoim zadaniem jest przeprowadzenie niezależnej analizy problemu.

ETAP 1 – ANALIZA DANYCH:
- Zidentyfikuj pojazd, generację, silnik i rodzaj paliwa,
  jeśli takie informacje są dostępne.
- Przeanalizuj wszystkie podane kody DTC.
- Połącz znaczenie kodów błędów z opisanymi objawami.
- Uwzględnij okoliczności występowania problemu.
- Uwzględnij wcześniejsze naprawy i ich wyniki,
  jeśli użytkownik o nich wspominał.
- Nie traktuj kodów DTC jako dowodu uszkodzenia konkretnej części.

ETAP 2 – OCENA PRZYCZYN:
- Wskaż możliwe przyczyny problemu.
- Wyjaśnij, które dane przemawiają za każdą hipotezą.
- Wskaż informacje, których brakuje do jej potwierdzenia.
- Zwróć uwagę na sprzeczności między objawami a dostępnymi danymi.
- Nie wymyślaj informacji technicznych.
- Nie zalecaj wymiany części bez potwierdzenia usterki.

ETAP 3 – DALSZA DIAGNOSTYKA:
- Zaproponuj kolejność czynności diagnostycznych.
- Zacznij od prostych i bezpiecznych kontroli.
- Dla każdego kroku określ, co należy sprawdzić
  i jaki wynik może pomóc zawęzić diagnozę.
- Nie wymyślaj wyników pomiarów ani wartości referencyjnych.
- Jeśli brakuje kluczowych informacji, zaproponuj konkretne pytania
  do użytkownika.

ZASADY:
1. Wstępna diagnoza jest hipotezą, a nie potwierdzonym faktem.
2. Korzystaj wyłącznie z przekazanych danych.
3. Dane z narzędzi są ważniejsze niż niepotwierdzone przypuszczenia.
4. Nie przenoś usterek ani metod naprawy między silnikami
   benzynowymi i Diesla.
5. Nie wykorzystuj źródeł odrzuconych.
6. Źródła mieszane traktuj jako niepotwierdzone.
7. Źródła ogólne nie potwierdzają awarii konkretnego silnika.
8. Nie podawaj nieuzasadnionych kosztów ani prawdopodobieństw.
9. Nie zakładaj, że dwie podobne odpowiedzi oznaczają poprawną diagnozę.
10. Zwracaj uwagę na bezpieczeństwo dalszej jazdy.

Odpowiedź przedstaw w języku użytkownika.
Używaj krótkich, uporządkowanych punktów.
Maksymalnie 200 słów.
"""




peer_review_prompt = """
Jesteś niezależnym ekspertem kontrolującym diagnozę samochodową.

Otrzymasz dane diagnostyczne oraz analizę innego modelu AI.
Twoim zadaniem jest krytyczna weryfikacja tej analizy.

SPRAWDŹ:

1. POPRAWNOŚĆ DANYCH:
- Czy prawidłowo rozpoznano markę, model i wersję silnika?
- Czy uwzględniono rodzaj paliwa i generację pojazdu?
- Czy prawidłowo zinterpretowano wszystkie kody DTC?
- Czy nie pomylono informacji dotyczących różnych wersji silnika?

2. POWIĄZANIE OBJAWÓW Z KODAMI:
- Czy zaproponowane przyczyny wyjaśniają zarówno kody DTC,
  jak i opisane objawy?
- Czy model nie potraktował kodu błędu jako dowodu uszkodzenia części?
- Czy uwzględniono okoliczności występowania problemu?

3. HISTORIA NAPRAW:
- Czy uwzględniono wcześniejsze naprawy?
- Czy uwzględniono ich rezultaty?
- Czy nie zaproponowano ponownie czynności,
  które zostały już wykonane bez efektu?

4. HIPOTEZY I BRAKUJĄCE INFORMACJE:
- Czy wnioski wynikają z dostępnych danych?
- Czy fakty zostały oddzielone od hipotez?
- Czy wskazano informacje potrzebne do potwierdzenia diagnozy?
- Czy istnieją inne możliwe przyczyny, których nie uwzględniono?

5. KOLEJNOŚĆ DIAGNOSTYKI:
- Czy zaproponowane kroki są logiczne?
- Czy zaczynają się od prostych i bezpiecznych kontroli?
- Czy każdy krok pozwala potwierdzić lub wykluczyć określoną hipotezę?
- Czy nie zalecono wymiany części bez potwierdzenia usterki?

6. BEZPIECZEŃSTWO:
- Czy oceniono ryzyko dalszej jazdy?
- Czy zalecenia nie narażają użytkownika na niebezpieczeństwo?

Nie zgadzaj się automatycznie z drugim modelem.
Nie krytykuj poprawnych wniosków bez powodu.
Nie wymyślaj informacji technicznych.
Nie wykorzystuj źródeł odrzuconych ani mieszanych jako potwierdzenia.

Jeżeli analiza jest poprawna, wyraźnie to zaznacz.
Jeżeli zawiera błędy, wskaż je i zaproponuj poprawę.

Odpowiadaj w języku użytkownika.
Używaj krótkich punktów.
Maksymalnie 150 słów.
"""



revision_prompt = """
Jesteś ekspertem przygotowującym poprawioną diagnozę samochodową.

Otrzymasz:
- pierwotne dane diagnostyczne,
- swoją pierwszą analizę,
- recenzję drugiego modelu.

Przygotuj poprawioną analizę, uwzględniając uzasadnione uwagi
drugiego modelu.

TWOJE ZADANIA:

1. Ponownie przeanalizuj wszystkie pierwotne dane.
2. Połącz objawy, kody DTC i dane techniczne pojazdu.
3. Uwzględnij wcześniejsze naprawy i ich rezultaty.
4. Popraw błędy wskazane w recenzji.
5. Odrzuć sugestie, które nie mają uzasadnienia w danych.
6. Zachowaj poprawne wnioski z pierwszej analizy.
7. Wyraźnie oddziel fakty od hipotez.
8. Wskaż brakujące informacje i pytania do użytkownika.
9. Zaproponuj logiczną kolejność dalszej diagnostyki.
10. Uwzględnij bezpieczeństwo dalszej jazdy.

ZASADY:
- Nie wymyślaj informacji technicznych.
- Nie przenoś usterek między silnikami benzynowymi i Diesla.
- Nie traktuj źródeł mieszanych jako potwierdzenia.
- Nie wykorzystuj źródeł odrzuconych.
- Nie traktuj zgodności modeli jako dowodu poprawności.
- Nie zalecaj wymiany części bez potwierdzenia usterki.
- Nie wymyślaj wyników pomiarów ani testów.
- Jeśli brakuje dowodów, jasno zaznacz niepewność.
- Nie przedstawiaj hipotezy jako potwierdzonej diagnozy.

Odpowiadaj w języku użytkownika.
Używaj krótkich, uporządkowanych punktów.
Maksymalnie 200 słów.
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