
import re

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

from diagnostics.source_filter import (
    detect_fuel_type,
    detect_vehicle,
    extract_dtc,
    detect_engine_codes,
    detect_generations,
    detect_displacements,
)

load_dotenv()

# Konfiguracja wyszukiwarki internetowej.
web_search_tool = TavilySearch(
    max_results=7,
    topic="general",
    search_depth="basic",
    country="poland",
    include_answer=False,
    include_raw_content=False,
)

# Minimalna ocena trafności wyników RAG.
MIN_RAG_RELEVANCE = 0.45

CURRENT_INFORMATION_PATTERNS = [
    r"\baktualn\w*\b",
    r"\bnajnowsz\w*\b",
    r"\bobecnie\b",
    r"\bteraz\b",
    r"\bkampani\w* serwisow\w*\b",
    r"\bakcj\w* serwisow\w*\b",
    r"\btsb\b",
    r"\brecall\b",
    r"\bwycofan\w* z rynku\b",
    r"\bbiuletyn\w* techniczn\w*\b",
]

INSUFFICIENT_INFORMATION_PATTERNS = [
    r"\bbrak (?:danych|informacji|wyników)\b",
    r"\bniewystarczaj\w* (?:danych|informacji)\b",
    r"\bnie znaleziono\b",
    r"\bnie udało się ustalić\b",
    r"\bnie zawiera wystarczaj\w*\b",
    r"\bpotrzebne są dodatkowe informacje\b",
]

EXPLICIT_WEB_PATTERNS = [
    r"\bwyszukaj w internecie\b",
    r"\bsprawdź w internecie\b",
    r"\bznajdź w sieci\b",
    r"\bźródła internetowe\b",
    r"\bsprawdź online\b",
]

SYMPTOM_PATTERNS = [
    r"\butrat\w+ moc\w*",
    r"\btrac\w+ moc\w*",
    r"\bbrak moc\w*",
    r"\bszarp\w*",
    r"\bdrgani\w*",
    r"\bwibrac\w*",
    r"\bpiszcz\w*",
    r"\bstuk\w*",
    r"\bdym\w*",
    r"\bnierówn\w* prac\w*",
    r"\bgaśn\w*",
    r"\bnie odpala\b",
    r"\btrudn\w* rozruch\w*",
    r"\bprzegrzew\w*",
    r"\bwyciek\w*",
    r"\bubywa płynu\b",
    r"\bkontrolk\w*",
    r"\bhałas\w*",
    r"\bświst\w*",
    r"\bściąga\w*",
    r"\bmiękki pedał\b",
    r"\bzapach spalenizny\b",
]


def _contains_pattern(text: str, patterns: list[str]) -> bool:
    """Sprawdza, czy tekst zawiera jeden ze wskazanych wzorców."""
    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def _get_tool_blocks(retrieved_data: str) -> dict[str, list[str]]:
    """
    Rozdziela dane zwrócone przez narzędzia.

    Zachowuje wszystkie wywołania tego samego narzędzia.
    """
    tools = {}

    blocks = re.split(r"(?=Tool:\s*)", retrieved_data)

    for block in blocks:
        block = block.strip()

        if not block:
            continue

        match = re.match(
            r"Tool:\s*([^\s]+)",
            block,
            re.IGNORECASE
        )

        if match:
            tool_name = match.group(1).lower()
            tools.setdefault(tool_name, []).append(block)

    return tools


def _check_dtc_result(
    human_message: str,
    tool_blocks: dict[str, list[str]]
) -> tuple[bool, str]:
    """
    Sprawdza, czy lokalna baza zwróciła wszystkie podane kody DTC.
    """
    dtc_codes = extract_dtc(human_message)

    if not dtc_codes:
        return True, "Nie podano kodu DTC."

    dtc_blocks = tool_blocks.get("search_dtc_tool", [])

    if not dtc_blocks:
        return False, "Nie wykonano wyszukiwania kodu DTC w bazie."

    dtc_data = "\n\n".join(dtc_blocks)

    if "nie znaleziono kodu" in dtc_data.lower():
        return False, "Lokalna baza nie zawiera wszystkich podanych kodów DTC."

    found_codes = {
        match.upper()
        for match in re.findall(
            r"(?m)^\s*(?:Data:\s*)?Kod:\s*([PCBU][0-9A-F]{4})\s*$",
            dtc_data,
            re.IGNORECASE
        )
    }

    missing_codes = dtc_codes - found_codes

    if missing_codes:
        return (
            False,
            "Nie znaleziono wszystkich kodów DTC: "
            + ", ".join(sorted(missing_codes))
        )

    return True, "Wszystkie podane kody DTC znaleziono w lokalnej bazie."


def _get_rag_relevance(
    tool_blocks: dict[str, list[str]]
) -> tuple[float | None, bool]:
    """
    Odczytuje najwyższą ocenę trafności ze wszystkich wyników RAG.

    Returns:
        Najwyższa ocena i informacja, czy wykonano wyszukiwanie RAG.
    """
    rag_blocks = tool_blocks.get("search_knowledge_tool", [])

    if not rag_blocks:
        return None, False

    rag_data = "\n\n".join(rag_blocks)

    scores = re.findall(
        r"Trafność:\s*(0(?:\.\d+)?|1(?:\.0+)?)",
        rag_data,
        re.IGNORECASE
    )

    if not scores:
        return None, True

    return max(float(score) for score in scores), True


def should_search_web(
    human_message: str,
    initial_diagnosis: str,
    retrieved_data: str,
) -> tuple[bool, str]:
    """
    Ocenia, czy lokalne dane wystarczają do dalszej diagnostyki.

    Decyzja uwzględnia:
    - prośbę o wyszukiwanie internetowe,
    - potrzebę aktualnych informacji,
    - braki wskazane przez agenta,
    - poprawność wyszukania kodów DTC,
    - trafność wyników lokalnego RAG.
    """
    combined_message = f"{human_message}\n{initial_diagnosis}"

    if _contains_pattern(combined_message, EXPLICIT_WEB_PATTERNS):
        return True, "Użytkownik poprosił o wyszukanie informacji w internecie."

    if _contains_pattern(combined_message, CURRENT_INFORMATION_PATTERNS):
        return True, "Potrzebne są aktualne informacje techniczne."

    if _contains_pattern(
        initial_diagnosis,
        INSUFFICIENT_INFORMATION_PATTERNS
    ):
        return True, "Wstępna diagnoza wskazuje na brak wystarczających danych."

    tool_blocks = _get_tool_blocks(retrieved_data)

    if not tool_blocks:
        return True, "Lokalne narzędzia nie zwróciły żadnych danych."

    # Sprawdzenie kodów błędów.
    dtc_found, dtc_reason = _check_dtc_result(
        human_message,
        tool_blocks
    )

    if not dtc_found:
        return True, dtc_reason

    # Sprawdzenie trafności wyników RAG.
    rag_score, rag_executed = _get_rag_relevance(tool_blocks)

    if rag_executed and rag_score is None:
        return True, "RAG nie zwrócił ocen trafności wyników."

    if rag_executed and rag_score < MIN_RAG_RELEVANCE:
        return (
            True,
            f"Wyniki RAG mają zbyt niską trafność ({rag_score:.2f})."
        )

    # Sprawdzenie, czy użytkownik opisał objawy.
    has_symptoms = _contains_pattern(
        human_message,
        SYMPTOM_PATTERNS
    )

    if not rag_executed:
        # Sam kod DTC nie wymaga dodatkowego wyszukiwania RAG.
        if extract_dtc(human_message) and not has_symptoms:
            return (
                False,
                dtc_reason + " Użytkownik nie opisał dodatkowych objawów."
    )

        return True, "Brakuje wyników lokalnej analizy objawów."

    return (
        False,
        f"Lokalne dane wystarczają. Najwyższa trafność RAG: {rag_score:.2f}."
    )


def build_search_query(human_message: str) -> str:
    """
    Buduje zapytanie diagnostyczne na podstawie danych samochodu.

    Wykorzystuje informacje podane przez użytkownika.
    Nie dopisuje nieznanych parametrów pojazdu.
    """
    message = re.sub(r"\s+", " ", human_message).strip()

    makes, models = detect_vehicle(message)
    fuel_type = detect_fuel_type(message)
    dtc_codes = extract_dtc(message)
    generations = detect_generations(message)
    engine_codes = detect_engine_codes(message)
    displacements = detect_displacements(message)

    query_parts = []

    query_parts.extend(sorted(makes))
    query_parts.extend(sorted(models))

    for model_generations in generations.values():
        query_parts.extend(sorted(model_generations))

    query_parts.extend(sorted(displacements))
    query_parts.extend(sorted(engine_codes))

    if fuel_type == "diesel":
        query_parts.append("diesel")
    elif fuel_type == "petrol":
        query_parts.append("petrol gasoline")

    query_parts.extend(sorted(dtc_codes))
    query_parts.append(message)

    query_parts.extend([
        "technical diagnosis",
        "common causes",
        "troubleshooting",
    ])

    unique_parts = list(dict.fromkeys(query_parts))

    return " ".join(unique_parts)
