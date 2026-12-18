
import json
import re
from urllib.parse import urlparse


DIESEL_PATTERNS = [
    r"\btdi\b", r"\bcrdi\b", r"\bcdti\b", r"\bhdi\b",
    r"\bdci\b", r"\bbluehdi\b", r"\bdiesel\b",
    r"\bdiesla\b", r"\bwysokoprężn\w*\b",
    r"\bsilnik wysokoprężny\b", r"\bolej napędowy\b",
]

PETROL_PATTERNS = [
    r"\btsi\b", r"\btfsi\b", r"\bfsi\b", r"\bgti\b",
    r"\bmpi\b", r"\bbenzyn\w*\b", r"\bpetrol\b",
    r"\bgasoline\b", r"\bsilnik benzynowy\b",
]

MAKE_PATTERNS = {
    "volkswagen": [r"\bvolkswagen\b", r"\bvw\b"],
    "audi": [r"\baudi\b"],
    "skoda": [r"\bskoda\b", r"\bškoda\b"],
    "seat": [r"\bseat\b"],
    "bmw": [r"\bbmw\b"],
    "mercedes": [r"\bmercedes(?:-benz)?\b"],
    "toyota": [r"\btoyota\b"],
    "ford": [r"\bford\b"],
    "opel": [r"\bopel\b"],
    "renault": [r"\brenault\b"],
    "peugeot": [r"\bpeugeot\b"],
    "citroen": [r"\bcitroen\b", r"\bcitroën\b"],
    "honda": [r"\bhonda\b"],
    "mazda": [r"\bmazda\b"],
    "hyundai": [r"\bhyundai\b"],
    "kia": [r"\bkia\b"],
}

MODEL_PATTERNS = {
    "passat": [r"\bpassat\b"],
    "golf": [r"\bgolf\b"],
    "a4": [r"\ba4\b"],
    "a3": [r"\ba3\b"],
    "a6": [r"\ba6\b"],
    "octavia": [r"\boctavia\b"],
    "superb": [r"\bsuperb\b"],
    "leon": [r"\bleon\b"],
    "3 series": [r"\b3 series\b", r"\bseria 3\b"],
    "5 series": [r"\b5 series\b", r"\bseria 5\b"],
}

# Domeny, które nie powinny być traktowane jako źródła diagnostyczne.
BLOCKED_DOMAINS = {
    "facebook.com",
    "aliexpress.com",
    "alibaba.com",
    "ebay.com",
    "amazon.com",
    "olx.pl",
    "allegro.pl",
}

GENERIC_SOURCE_DOMAINS = {
    "ross-tech.com",
    "obd-codes.com",
}


def find_matches(text: str, patterns: list[str]) -> bool:
    """Sprawdza, czy tekst zawiera przynajmniej jedno dopasowanie."""
    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def detect_fuel_type(text: str) -> str:
    """Rozpoznaje rodzaj paliwa: diesel, petrol, mixed lub unknown."""
    is_diesel = find_matches(text, DIESEL_PATTERNS)
    is_petrol = find_matches(text, PETROL_PATTERNS)

    if is_diesel and is_petrol:
        return "mixed"
    if is_diesel:
        return "diesel"
    if is_petrol:
        return "petrol"
    return "unknown"


def detect_vehicle(text: str) -> tuple[set[str], set[str]]:
    """Rozpoznaje marki i modele samochodów."""
    makes = {
        make for make, patterns in MAKE_PATTERNS.items()
        if find_matches(text, patterns)
    }
    models = {
        model for model, patterns in MODEL_PATTERNS.items()
        if find_matches(text, patterns)
    }
    return makes, models


def extract_dtc(text: str) -> set[str]:
    """Wyodrębnia kody błędów OBD-II."""
    return {
        code.upper()
        for code in re.findall(
            r"\bP[0-9A-F]{4}\b", text, re.IGNORECASE
        )
    }


def is_blocked_domain(url: str) -> bool:
    """Sprawdza, czy adres należy do zablokowanej domeny."""
    try:
        hostname = (urlparse(url).hostname or "").lower()
        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in BLOCKED_DOMAINS
        )
    except ValueError:
        return True



def extract_tavily_results(retrieved_data: str) -> list[dict]:
    """Odczytuje wyniki Tavily z bloków danych narzędzi."""
    results = []

    blocks = re.split(
        r"(?m)(?=^Tool: )",
        retrieved_data
    )

    for block in blocks:
        if not block.startswith("Tool: tavily_search"):
            continue

        match = re.search(
            r"(?s)\nData:\s*(.*)",
            block
        )

        if not match:
            continue

        try:
            search_data = json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            continue

        if isinstance(search_data, dict):
            results.extend(search_data.get("results", []))

    return results


def format_results(results: list[dict]) -> str:
    """Formatuje wyniki wyszukiwania."""
    formatted = []

    for result in results:
        formatted.append(
            f"Tytuł: {result.get('title', '')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Treść: {result.get('content', '')}"
        )

    return "\n\n".join(formatted)


def filter_tavily_results(
    retrieved_data: str,
    human_message: str
) -> str:
    """
    Filtruje wyniki Tavily według samochodu, paliwa i kodu błędu.

    Do wyniku zwracanego modelom trafiają wyłącznie:
    - źródła dopasowane,
    - źródła ogólne,
    - źródła mieszane, wyraźnie oznaczone jako niepotwierdzone.

    Źródła odrzucone pozostają poza kontekstem modeli.
    """

    target_fuel = detect_fuel_type(human_message)
    target_makes, target_models = detect_vehicle(human_message)
    target_dtc = extract_dtc(human_message)

    matched = []
    general = []
    mixed = []

    # Zachowanie danych z lokalnych narzędzi DTC i RAG.
    blocks = re.split(r"(?m)(?=^Tool: )", retrieved_data)
    other_tools_data = [
        block.strip()
        for block in blocks
        if block.strip()
        and not block.startswith("Tool: tavily_search")
    ]

    for result in extract_tavily_results(retrieved_data):
        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")
        source_text = f"{title} {url} {content}"

        if not isinstance(url, str) or not url.startswith(
            ("http://", "https://")
        ):
            continue

        if is_blocked_domain(url):
            continue

        source_fuel = detect_fuel_type(source_text)
        source_makes, source_models = detect_vehicle(source_text)
        source_dtc = extract_dtc(source_text)

        # Odrzucenie innej marki.
        if (
            target_makes
            and source_makes
            and target_makes.isdisjoint(source_makes)
        ):
            continue

        # Odrzucenie innego rodzaju paliwa.
        if (
            target_fuel in ("diesel", "petrol")
            and source_fuel in ("diesel", "petrol")
            and target_fuel != source_fuel
        ):
            continue

        # Źródła obejmujące benzynę i Diesla są niejednoznaczne.
        if (
            target_fuel in ("diesel", "petrol")
            and source_fuel == "mixed"
        ):
            mixed.append(result)
            continue

        # Odrzucenie źródeł dotyczących innego kodu błędu.
        if target_dtc and source_dtc and target_dtc.isdisjoint(source_dtc):
            continue

        vehicle_match = (
            bool(target_models)
            and bool(target_models.intersection(source_models))
            and (
                not target_makes
                or not source_makes
                or bool(target_makes.intersection(source_makes))
            )
        )

        fuel_match = (
            target_fuel in ("diesel", "petrol")
            and source_fuel == target_fuel
        )

        dtc_match = bool(target_dtc.intersection(source_dtc))

        if vehicle_match and fuel_match:
            matched.append(result)
            continue

        if (
            fuel_match
            and not source_models
            and not source_makes
        ):
            general.append(result)
            continue

        domain = (urlparse(url).hostname or "").lower()
        is_generic_domain = any(
            domain == item or domain.endswith("." + item)
            for item in GENERIC_SOURCE_DOMAINS
        )

        if is_generic_domain and dtc_match:
            general.append(result) 

    sections = []

    if other_tools_data:
        sections.extend(other_tools_data)

    if matched:
        sections.append(
            "ŹRÓDŁA DOPASOWANE:\n" + format_results(matched)
        )

    if general:
        sections.append(
            "ŹRÓDŁA OGÓLNE:\n" + format_results(general)
        )

    if target_fuel == "unknown":
        sections.append(
            "UWAGA: Nie rozpoznano rodzaju paliwa w opisie użytkownika."
        )

    return "\n\n".join(sections)
