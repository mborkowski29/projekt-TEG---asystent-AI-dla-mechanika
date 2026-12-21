
import json

from ai.diagnostics_agent import run_diagnostics_agent
from ai.debate import run_debate
from ai.summarizer import run_summarizer

from diagnostics.source_filter import filter_tavily_results
from diagnostics.web_search import web_search_tool, build_search_query


def run_diagnostics_pipeline(human_message: str, messages: list) -> tuple[str, str]:
    """
    Uruchamia kompletny proces diagnostyki samochodowej
    z uwzględnieniem historii rozmowy.
    """

    # Zebranie wiadomości użytkownika z bieżącej rozmowy.
    conversation_context = "\n".join(
        message.content
        for message in messages
        if message.type == "human"
    )

    # Etap 1 - wstępna diagnoza i lokalna baza wiedzy.
    initial_diagnosis, retrieved_data = run_diagnostics_agent(
        messages
    )

    # Etap 2 - przygotowanie zapytania do wyszukiwarki.
    search_query = build_search_query(conversation_context)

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
        conversation_context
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
        token_usage
    ) = run_debate(
        conversation_context,
        initial_diagnosis,
        filtered_data
    )

    # Etap 6 - przygotowanie końcowej odpowiedzi.
    final_response, selected_model = run_summarizer(
        conversation_context,
        initial_diagnosis,
        filtered_data,
        gpt_revision,
        claude_revision,
        token_usage
    )

    return final_response, selected_model
