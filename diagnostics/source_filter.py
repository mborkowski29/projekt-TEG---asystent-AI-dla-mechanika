
import json
import re
from urllib.parse import urlparse


# Wzorce rozpoznające rodzaj paliwa.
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

# Rozpoznawane marki i ich warianty zapisu.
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

# Rozpoznawane modele.
MODEL_PATTERNS = {
    "passat": [r"\bpassat\b"],
    "golf": [r"\bgolf\b"],
    "a4": [r"\ba4\b"],
    "a3": [r"\ba3\b"],
    "a6": [r"\ba6\b"],
    "octavia": [r"\boctavia\b"],
    "superb": [r"\bsuperb\b"],
    "leon": [r"\bleon\b"],
    "3 series": [r"\b3\s*series\b", r"\bseria\s*3\b"],
    "5 series": [r"\b5\s*series\b", r"\bseria\s*5\b"],
    "corsa": [r"\bcorsa\b"],
}

# Wzorce generacji powiązane z konkretnymi modelami.
GENERATION_PATTERNS = {
    "passat": [
        r"\bpassat\s*(B[3-9])\b",
        r"\b(B[3-9])\s*passat\b",
    ],
    "golf": [
        r"\bgolf\s*(?:MK\s*)?([4-8])\b",
        r"\bgolf\s*(IV|V|VI|VII|VIII)\b",
        r"\b(MK\s*[4-8])\s*golf\b",
    ],
    "corsa": [
        r"\bcorsa\s*([A-F])\b",
        r"\b([A-F])\s*corsa\b",
    ],
    "a4": [r"\ba4\s*(B[5-9])\b"],
    "a3": [r"\ba3\s*(8[PLVY])\b"],
    "a6": [r"\ba6\s*(C[4-8])\b"],
    "octavia": [r"\boctavia\s*([1-4])\b"],
    "superb": [r"\bsuperb\s*([1-3])\b"],
}

# Domeny, których wyników nie przekazujemy do analizy.
BLOCKED_DOMAINS = {
    "facebook.com",
    "aliexpress.com",
    "alibaba.com",
    "ebay.com",
    "amazon.com",
    "olx.pl",
    "allegro.pl",
}

# Domeny często zawierające ogólną dokumentację diagnostyczną.
GENERIC_SOURCE_DOMAINS = {
    "ross-tech.com",
    "obd-codes.com",
}


def find_matches(text: str, patterns: list[str]) -> bool:
    """Sprawdza, czy tekst pasuje do przynajmniej jednego wzorca."""
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def detect_fuel_type(text: str) -> str:
    """
    Rozpoznaje rodzaj paliwa.

    Zwraca: diesel, petrol, mixed albo unknown.
    """
    diesel = find_matches(text, DIESEL_PATTERNS)
    petrol = find_matches(text, PETROL_PATTERNS)

    if diesel and petrol:
        return "mixed"
    if diesel:
        return "diesel"
    if petrol:
        return "petrol"
    return "unknown"


def detect_vehicle(text: str) -> tuple[set[str], set[str]]:
    """
    Rozpoznaje marki i modele samochodów.

    Zachowuje dotychczasowy interfejs funkcji.
    """
    makes = {
        make
        for make, patterns in MAKE_PATTERNS.items()
        if find_matches(text, patterns)
    }

    models = {
        model
        for model, patterns in MODEL_PATTERNS.items()
        if find_matches(text, patterns)
    }

    return makes, models


def detect_generations(text: str) -> dict[str, set[str]]:
    """Rozpoznaje generacje modeli, np. Passat B7 lub Corsa D."""
    generations = {}

    for model, patterns in GENERATION_PATTERNS.items():
        found = set()

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                value = match.group(1).upper().replace(" ", "")

                if model == "golf":
                    value = value.replace("MK", "")
                    roman_to_number = {
                        "IV": "4", "V": "5", "VI": "6",
                        "VII": "7", "VIII": "8",
                    }
                    value = roman_to_number.get(value, value)

                found.add(value)

        if found:
            generations[model] = found

    return generations



def detect_engine_codes(text: str) -> set[str]:
    """
    Rozpoznaje kody silników w kontekście informacji o silniku.

    Nie traktuje zwykłych słów występujących po oznaczeniu paliwa
    jako kodów silnika.
    """
    patterns = [
        r"\b(?:kod silnika|engine code|silnik)\s*[:=]\s*([A-Z0-9]{3,6})\b",
        r"\b(?:TDI|TSI|TFSI|FSI|HDI|CRDI|CDTI|DCI)\s*[\(\[]\s*([A-Z0-9]{3,6})\s*[\)\]]",
        r"\b([A-Z]{2,4}\d{0,2})\s+(?:engine|silnik)\b",
    ]

    excluded = {
        "TDI", "TSI", "TFSI", "FSI", "HDI", "CRDI",
        "CDTI", "DCI", "DTC", "OBD", "VIN",
    }

    codes = set()

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            code = match.group(1).upper()
            if code not in excluded:
                codes.add(code)

    return codes



def detect_displacements(text: str) -> set[str]:
    """Rozpoznaje pojemności silników, np. 1.9 lub 2.0."""
    return {
        match.group(1).replace(",", ".")
        for match in re.finditer(
            r"\b([1-8][.,]\d)\s*(?:TDI|TSI|TFSI|FSI|HDI|CRDI|CDTI|DCI|l|L|lit(?:er|ra|ry)?)?\b",
            text,
            re.IGNORECASE,
        )
    }


def extract_dtc(text: str) -> set[str]:
    """Wyodrębnia samochodowe kody błędów, np. P0299 lub U0100."""
    return {
        match.upper()
        for match in re.findall(
            r"\b[PCBU][0-9A-F]{4}\b",
            text,
            re.IGNORECASE,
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


def is_generic_domain(url: str) -> bool:
    """Sprawdza, czy adres należy do znanej domeny diagnostycznej."""
    try:
        hostname = (urlparse(url).hostname or "").lower()
        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in GENERIC_SOURCE_DOMAINS
        )
    except ValueError:
        return False


def extract_tavily_results(retrieved_data: str) -> tuple[list[str], list[dict]]:
    """
    Rozdziela wyniki Tavily od danych zwróconych przez inne narzędzia.

    Obsługuje format:
    Tool: tavily_search
    Data: {"results": [...]}
    """
    other_tools = []
    tavily_results = []

    blocks = re.split(r"(?=Tool:\s*)", retrieved_data)

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        if not re.match(r"Tool:\s*tavily_search\b", block, re.IGNORECASE):
            other_tools.append(block)
            continue

        data_match = re.search(r"Data:\s*(\{.*\})", block, re.DOTALL)

        if not data_match:
            continue

        try:
            data = json.loads(data_match.group(1))
        except json.JSONDecodeError:
            continue

        if isinstance(data, dict):
            results = data.get("results", [])
            if isinstance(results, list):
                tavily_results.extend(
                    item for item in results if isinstance(item, dict)
                )

    return other_tools, tavily_results


def format_results(results: list[dict]) -> str:
    """Formatuje wyniki wyszukiwania do postaci tekstowej."""
    formatted = []

    for result in results:
        title = result.get("title", "Brak tytułu")
        url = result.get("url", "")
        content = result.get("content", "")

        formatted.append(
            f"Tytuł: {title}\nURL: {url}\nTreść: {content}"
        )

    return "\n\n".join(formatted)


def _classify_result(
    result: dict,
    target_makes: set[str],
    target_models: set[str],
    target_generations: dict[str, set[str]],
    target_fuel: str,
    target_dtc: set[str],
    target_engine_codes: set[str],
    target_displacements: set[str],
) -> str:
    """
    Klasyfikuje wynik jako matched, general, mixed albo rejected.

    Brak informacji nie jest traktowany jako sprzeczność.
    Jawna niezgodność pojazdu lub paliwa powoduje odrzucenie.
    """
    url = result.get("url", "")
    title = str(result.get("title", ""))
    content = str(result.get("content", ""))
    source_text = f"{title} {content}"

    if not url.startswith(("http://", "https://")):
        return "rejected"

    if is_blocked_domain(url):
        return "rejected"

    source_makes, source_models = detect_vehicle(source_text)
    source_generations = detect_generations(source_text)
    source_fuel = detect_fuel_type(source_text)
    source_dtc = extract_dtc(source_text)
    source_engine_codes = detect_engine_codes(source_text)
    source_displacements = detect_displacements(source_text)

    # Jawna niezgodność marki.
    if target_makes and source_makes and not target_makes.intersection(source_makes):
        return "rejected"

    # Jawna niezgodność modelu.
    if target_models and source_models and not target_models.intersection(source_models):
        return "rejected"

    # Generację porównujemy tylko wtedy, gdy źródło i zapytanie
    # odnoszą się do tego samego modelu.
    for model in target_models.intersection(source_models):
        target_gen = target_generations.get(model, set())
        source_gen = source_generations.get(model, set())

        if target_gen and source_gen and not target_gen.intersection(source_gen):
            return "rejected"

    # Jawna niezgodność rodzaju paliwa.
    if target_fuel in {"diesel", "petrol"} and source_fuel in {"diesel", "petrol"}:
        if target_fuel != source_fuel:
            return "rejected"

    # Jawna niezgodność kodu błędu.
    if target_dtc and source_dtc and not target_dtc.intersection(source_dtc):
        return "rejected"

    # Jawna niezgodność kodu silnika.
    if (
        target_engine_codes
        and source_engine_codes
        and not target_engine_codes.intersection(source_engine_codes)
    ):
        return "rejected"

    # Jawna niezgodność pojemności.
    if (
        target_displacements
        and source_displacements
        and not target_displacements.intersection(source_displacements)
    ):
        return "rejected"

    # Źródło dotyczące kilku rodzajów paliwa jest niejednoznaczne.
    if source_fuel == "mixed":
        return "mixed"

    # Źródło z dopasowanym pojazdem.
    vehicle_match = (
        bool(target_models.intersection(source_models))
        or bool(target_makes.intersection(source_makes) and not source_models)
    )

    # Brak konfliktu i zgodny kod DTC pozwalają wykorzystać
    # ogólną dokumentację diagnostyczną.
    dtc_match = bool(target_dtc.intersection(source_dtc))

    if vehicle_match:
        # Vehicle matches, but fuel type remains unconfirmed
        if target_fuel in {"diesel", "petrol"} and source_fuel == "unknown":
            return "general"
        return "matched"

    if dtc_match:
        return "general"

    # Ogólne źródła o danym rodzaju silnika/paliwa.
    if target_fuel in {"diesel", "petrol"} and source_fuel == target_fuel:
        if not source_makes and not source_models:
            return "general"

    # Ogólna dokumentacja diagnostyczna może być przydatna,
    # jeśli nie zawiera jawnych sprzeczności.
    if is_generic_domain(url) and (dtc_match or not target_models):
        return "general"

    # Materiał o pojemności lub kodzie silnika bez konfliktu.
    if target_engine_codes.intersection(source_engine_codes):
        return "general"

    if target_displacements.intersection(source_displacements):
        return "general"

    return "rejected"


def filter_tavily_results(
    retrieved_data: str,
    human_message: str,
) -> str:
    """
    Filtruje wyniki Tavily według parametrów pojazdu i kodów błędów.

    Zwraca osobne sekcje źródeł dopasowanych, ogólnych
    oraz mieszanych, których nie należy traktować jako potwierdzonych.
    """
    other_tools, results = extract_tavily_results(retrieved_data)

    target_makes, target_models = detect_vehicle(human_message)
    target_generations = detect_generations(human_message)
    target_fuel = detect_fuel_type(human_message)
    target_dtc = extract_dtc(human_message)
    target_engine_codes = detect_engine_codes(human_message)
    target_displacements = detect_displacements(human_message)

    matched = []
    general = []
    mixed = []

    for result in results:
        classification = _classify_result(
            result,
            target_makes,
            target_models,
            target_generations,
            target_fuel,
            target_dtc,
            target_engine_codes,
            target_displacements,
        )

        if classification == "matched":
            matched.append(result)
        elif classification == "general":
            general.append(result)
        elif classification == "mixed":
            mixed.append(result)

    sections = []

    if other_tools:
        sections.extend(other_tools)

    if matched:
        sections.append(
            "ŹRÓDŁA DOPASOWANE:\n" + format_results(matched)
        )

    if general:
        sections.append(
            "ŹRÓDŁA OGÓLNE:\n" + format_results(general)
        )

    if mixed:
        sections.append(
            "ŹRÓDŁA MIESZANE - NIEPOTWIERDZONE:\n"
            + format_results(mixed)
        )

    if target_fuel == "unknown":
        sections.append(
            "UWAGA: Nie udało się jednoznacznie rozpoznać rodzaju paliwa. "
            "Źródła nie zostały zweryfikowane pod tym kątem."
        )

    if not matched and not general:
        sections.append(
            "Nie znaleziono źródeł wystarczająco dopasowanych do pojazdu. "
            "Nie należy traktować odrzuconych wyników jako potwierdzenia diagnozy."
        )

    return "\n\n".join(sections)
