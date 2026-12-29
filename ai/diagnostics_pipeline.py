
import json

from ai.diagnostics_agent import run_diagnostics_agent
from ai.debate import run_debate
from ai.summarizer import run_summarizer

from diagnostics.source_filter import filter_tavily_results
from diagnostics.web_search import (
    web_search_tool,
    build_search_query,
    should_search_web,
)


def run_diagnostics_pipeline(human_message: str, messages: list) -> tuple[str, str]:
    """
    Uruchamia kompletny proces diagnostyki samochodowej
    z uwzględnieniem historii rozmowy i warunkowego wyszukiwania.
    """

    # Zebranie wiadomości użytkownika z bieżącej rozmowy.
    conversation_context = "\n".join(
        message.content
        for message in messages
        if message.type == "human"
    )

    # Etap 1 - wstępna diagnoza i lokalna baza wiedzy.
    initial_diagnosis, retrieved_data, agent_usage = run_diagnostics_agent(
        messages
    )

    # Etap 2 - ocena potrzeby wyszukiwania internetowego.
    search_needed, search_reason = should_search_web(
        conversation_context,
        initial_diagnosis,
        retrieved_data,
    )

    print("\n========== DECYZJA O WYSZUKIWANIU ==========\n")
    print(search_reason)

    # Etap 3 - opcjonalne wyszukiwanie internetowe.
    if search_needed:
        search_query = build_search_query(conversation_context)

        print("\n========== ZAPYTANIE TAVILY ==========\n")
        print(search_query)

        try:
            web_search_results = web_search_tool.invoke({
                "query": search_query
            })

            tavily_data = (
                "Tool: tavily_search\n"
                "Data: " + json.dumps(
                    web_search_results,
                    ensure_ascii=False,
                )
            )

            retrieved_data = (
                retrieved_data + "\n\n" + tavily_data
            ).strip()

        except Exception as error:
            # Błąd wyszukiwarki nie przerywa całej diagnostyki.
            print("\n========== BŁĄD WYSZUKIWANIA TAVILY ==========\n")
            print(f"Wyszukiwanie internetowe nie powiodło się: {error}")
            print("Kontynuowanie diagnostyki na podstawie danych lokalnych.")

    else:
        print("\nPominięto wyszukiwanie Tavily.")

    # Etap 4 - filtrowanie źródeł.
    filtered_data = filter_tavily_results(
        retrieved_data,
        conversation_context,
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
        claude_revision,
        token_usage,
    ) = run_debate(
        conversation_context,
        initial_diagnosis,
        filtered_data,
    )

    # Etap 6 - przygotowanie końcowej odpowiedzi.
    final_response, selected_model = run_summarizer(
        conversation_context,
        initial_diagnosis,
        filtered_data,
        gpt_revision,
        claude_revision,
        token_usage,
        agent_usage
    )

    return final_response, selected_model
