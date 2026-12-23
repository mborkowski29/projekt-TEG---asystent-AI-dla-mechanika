
import pytest

from diagnostics.web_search import should_search_web


def test_search_when_local_data_is_missing():
    should_search, reason = should_search_web(
        "Sprawdź ten samochód",
        "Wstępna analiza usterki.",
        ""
    )

    assert should_search is True
    assert reason


def test_search_for_current_information():
    should_search, _ = should_search_web(
        "Sprawdź aktualne biuletyny techniczne",
        "Wstępna analiza.",
        "Tool: search_knowledge_tool\nTrafność: 0.90"
    )

    assert should_search is True


def test_search_when_diagnosis_is_insufficient():
    should_search, _ = should_search_web(
        "Co oznacza ta usterka?",
        "Nie znaleziono wystarczających danych.",
        "Tool: search_knowledge_tool\nTrafność: 0.90"
    )

    assert should_search is True


def test_search_when_rag_relevance_is_too_low():
    should_search, _ = should_search_web(
        "Samochód piszczy podczas hamowania",
        "Wstępna diagnoza.",
        "Tool: search_knowledge_tool\nTrafność: 0.20"
    )

    assert should_search is True


def test_no_search_when_rag_relevance_is_high():
    should_search, reason = should_search_web(
        "Samochód piszczy podczas hamowania",
        "Znaleziono prawdopodobne przyczyny usterki.",
        (
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.85\n"
            "Treść: Zużyte klocki hamulcowe."
        )
    )

    assert should_search is False
    assert reason


def test_search_when_dtc_was_not_found():
    should_search, _ = should_search_web(
        "Volkswagen Passat B7 P0299",
        "Wstępna analiza.",
        (
            "Tool: search_dtc_tool\n"
            "Nie znaleziono kodu P0299 w bazie danych.\n\n"
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.90"
        )
    )

    assert should_search is True


def test_search_when_dtc_tool_was_not_used():
    should_search, _ = should_search_web(
        "Volkswagen Passat B7 P0299",
        "Wstępna analiza.",
        (
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.90"
        )
    )

    assert should_search is True


def test_no_search_when_dtc_and_rag_are_relevant():
    should_search, reason = should_search_web(
        "Volkswagen Passat B7 P0299",
        "Znaleziono informacje dotyczące usterki.",
        (
            "Tool: search_dtc_tool\n"
            "Kod: P0299\n"
            "Producent: GENERIC\n"
            "Opis: Niskie ciśnienie doładowania.\n\n"
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.88\n"
            "Treść: Utrata mocy silnika."
        )
    )

    assert should_search is False
    assert reason


@pytest.mark.parametrize(
    "score",
    ["0.10", "0.30", "0.44"]
)
def test_search_for_scores_below_threshold(score):
    should_search, _ = should_search_web(
        "Samochód traci moc",
        "Wstępna analiza.",
        f"Tool: search_knowledge_tool\nTrafność: {score}"
    )

    assert should_search is True


def test_no_search_when_only_dtc_is_provided():
    should_search, reason = should_search_web(
        "Volkswagen Passat B7 P0299",
        "Znaleziono opis kodu błędu.",
        (
            "Tool: search_dtc_tool\n"
            "Kod: P0299\n"
            "Producent: GENERIC\n"
            "Opis: Niskie ciśnienie doładowania.\n"
            "Kod ogólny: True"
        )
    )

    assert should_search is False
    assert "wszystkie podane kody dtc" in reason.lower()


def test_search_when_symptoms_are_provided_without_rag():
    should_search, reason = should_search_web(
        "Volkswagen Passat B7 P0299, samochód traci moc",
        "Znaleziono opis kodu błędu.",
        (
            "Tool: search_dtc_tool\n"
            "Kod: P0299\n"
            "Producent: GENERIC\n"
            "Opis: Niskie ciśnienie doładowania."
        )
    )

    assert should_search is True
    assert "analizy objawów" in reason


def test_multiple_dtc_tool_calls_are_combined():
    should_search, reason = should_search_web(
        "Volkswagen Passat P0299 P0420",
        "Znaleziono informacje o kodach.",
        (
            "Tool: search_dtc_tool\n"
            "Kod: P0299\n"
            "Producent: GENERIC\n"
            "Opis: Niskie ciśnienie doładowania.\n\n"
            "Tool: search_dtc_tool\n"
            "Kod: P0420\n"
            "Producent: GENERIC\n"
            "Opis: Wydajność katalizatora poniżej normy."
        )
    )

    assert should_search is False
    assert "wszystkie podane kody dtc" in reason.lower()


def test_search_when_one_of_multiple_dtc_codes_is_missing():
    should_search, reason = should_search_web(
        "Volkswagen Passat P0299 P0420",
        "Znaleziono informacje o kodach.",
        (
            "Tool: search_dtc_tool\n"
            "Kod: P0299\n"
            "Producent: GENERIC\n"
            "Opis: Niskie ciśnienie doładowania.\n\n"
            "Tool: search_dtc_tool\n"
            "Nie znaleziono kodu P0420 w bazie danych."
        )
    )

    assert should_search is True


def test_multiple_rag_tool_calls_use_highest_relevance():
    should_search, reason = should_search_web(
        "Samochód traci moc podczas przyspieszania",
        "Wstępna analiza.",
        (
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.30\n"
            "Treść: Ogólne informacje.\n\n"
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.85\n"
            "Treść: Możliwe problemy z układem doładowania."
        )
    )

    assert should_search is False
    assert "0.85" in reason


def test_no_search_when_rag_relevance_equals_threshold():
    should_search, reason = should_search_web(
        "Samochód traci moc",
        "Wstępna analiza.",
        (
            "Tool: search_knowledge_tool\n"
            "Trafność: 0.45\n"
            "Treść: Możliwe przyczyny utraty mocy."
        )
    )

    assert should_search is False
    assert reason


def test_no_search_when_dtc_has_data_prefix():
    should_search, reason = should_search_web(
        "Volkswagen Passat B7 P0298",
        "Znaleziono opis kodu błędu.",
        (
            "Tool: search_dtc_tool\n"
            "Data: Kod: P0298\n"
            "Producent: GENERIC\n"
            "Opis: Engine Oil Over Temperature."
        )
    )

    assert should_search is False
    assert "wszystkie podane kody dtc" in reason.lower()