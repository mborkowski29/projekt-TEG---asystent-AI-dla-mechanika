
import json

from ai.diagnostics_agent import run_diagnostics_agent
from ai.debate import run_debate
from ai.summarizer import run_summarizer

from diagnostics.source_filter import filter_tavily_results
from diagnostics.web_search import web_search_tool, build_search_query


def run_diagnostics_pipeline(human_message: str) -> str:
    """
    Uruchamia kompletny proces diagnostyki samochodowej.

    Etapy:
    1. Wstępna diagnoza i lokalna baza wiedzy.
    2. Wyszukiwanie internetowe.
    3. Filtrowanie źródeł.
    4. Debata modeli GPT i Claude.
    5. Przygotowanie końcowej odpowiedzi.
    """

    # Etap 1 - wstępna diagnoza.
    initial_diagnosis, retrieved_data = run_diagnostics_agent(
        human_message
    )

    # Etap 2 - przygotowanie zapytania do wyszukiwarki.
    search_query = build_search_query(human_message)

    print("\n========== ZAPYTANIE TAVILY ==========\n")
    print(search_query)

    # Etap 3 - wyszukiwanie internetowe.
    web_search_results = web_search_tool.invoke({
        "query": search_query
    })

    tavily_data = (
        "Tool: tavily_search\n"
        "Data: " + json.dumps(
            web_search_results,
            ensure_ascii=False
        )
    )

    retrieved_data = retrieved_data + "\n\n" + tavily_data

    # Etap 4 - filtrowanie źródeł.
    filtered_data = filter_tavily_results(
        retrieved_data,
        human_message
    )

    print("\n========== PRZEFILTROWANE ŹRÓDŁA ==========\n")
    print(filtered_data)

    # Etap 5 - debata modeli GPT i Claude.
    (
        gpt_analysis,
        claude_analysis,
        gpt_review,
        claude_review,
        gpt_revision,
        claude_revision
    ) = run_debate(
        human_message,
        initial_diagnosis,
        filtered_data
    )

    # Etap 6 - przygotowanie końcowej odpowiedzi.
    final_response = run_summarizer(
        human_message,
        initial_diagnosis,
        filtered_data,
        gpt_revision,
        claude_revision
    )

    return final_response
