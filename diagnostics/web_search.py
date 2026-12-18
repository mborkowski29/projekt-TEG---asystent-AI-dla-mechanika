
import re

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

from diagnostics.source_filter import (
    detect_fuel_type,
    detect_vehicle,
    extract_dtc,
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

    query_parts = []

    # Marka i model.
    if makes:
        query_parts.extend(sorted(makes))

    if models:
        query_parts.extend(sorted(models))

    # Generacja samochodu, np. B7, B8, MK6.
    generation = re.search(
        r"\b(?:B[3-9]|MK\s?\d+|MK\d+|E\d{2,3}|F\d{2,3})\b",
        message,
        re.IGNORECASE,
    )

    if generation:
        query_parts.append(generation.group(0).upper())

    # Pojemność silnika, np. 2.0, 1.9, 3.0.
    displacement = re.search(
        r"\b\d\.\d\b",
        message,
    )

    if displacement:
        query_parts.append(displacement.group(0))

    excluded_codes = {"TDI", "TSI", "FSI", "DTC", "OBD"}

    engine_codes = re.findall(
        r"\b(?:TDI|TSI|TFSI|FSI|HDI|CRDI|CDTI|DCI)"
        r"\s+([A-Z0-9]{3,4})\b",
        message,
        re.IGNORECASE,
    )

    engine_code = next(
        (
            code.upper()
            for code in engine_codes
            if code.upper() not in excluded_codes
        ),
        None,
    )

    if engine_code:
        query_parts.append(engine_code)

    # Rodzaj paliwa.
    if fuel_type == "diesel":
        query_parts.append("diesel")
    elif fuel_type == "petrol":
        query_parts.append("petrol gasoline")

    # Kody błędów.
    query_parts.extend(sorted(dtc_codes))

    # Zachowanie oryginalnego opisu objawów.
    query_parts.append(message)

    # Dodatkowy kontekst diagnostyczny.
    query_parts.extend([
        "technical diagnosis",
        "common causes",
        "troubleshooting",
    ])

    # Usunięcie powtarzających się elementów.
    unique_parts = list(dict.fromkeys(query_parts))

    return " ".join(unique_parts)
