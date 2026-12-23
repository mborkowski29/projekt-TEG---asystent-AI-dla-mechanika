
import json

import pytest

from diagnostics.source_filter import (
    detect_engine_codes,
    detect_fuel_type,
    detect_generations,
    detect_vehicle,
    extract_dtc,
    filter_tavily_results,
)


def make_retrieved_data(results):
    """Przygotowuje przykładową odpowiedź narzędzia Tavily."""
    return (
        "Tool: search_dtc_tool\n"
        "Data: lokalne dane diagnostyczne\n"
        "Tool: search_knowledge_tool\n"
        "Data: lokalna baza wiedzy\n"
        "Tool: tavily_search\n"
        f"Data: {json.dumps({'results': results}, ensure_ascii=False)}"
    )


def make_result(title, url, content):
    return {
        "title": title,
        "url": url,
        "content": content,
    }


@pytest.fixture
def passat_results():
    return [
        make_result(
            "Passat B7 2.0 TDI P0299",
            "https://example.com/passat-b7",
            "Volkswagen Passat B7 2.0 TDI, silnik CBAB, błąd P0299.",
        ),
        make_result(
            "Passat B5 1.9 TDI",
            "https://example.com/passat-b5",
            "Volkswagen Passat B5 1.9 TDI, problemy z turbosprężarką.",
        ),
        make_result(
            "Passat 2.0 TDI",
            "https://example.com/passat-tdi",
            "Volkswagen Passat 2.0 TDI - typowe problemy silnika.",
        ),
        make_result(
            "Audi A4 2.0 TDI P0299",
            "https://example.com/audi-a4",
            "Audi A4 2.0 TDI, błąd P0299.",
        ),
        make_result(
            "Ogólne wyjaśnienie błędu P0299",
            "https://example.com/dtc-p0299",
            "Kod P0299 oznacza zbyt niskie ciśnienie doładowania.",
        ),
        make_result(
            "Silnik benzynowy TSI",
            "https://example.com/passat-tsi",
            "Volkswagen Passat 2.0 TSI, benzyna, problemy z mocą.",
        ),
        make_result(
            "Źródło mieszane",
            "https://example.com/mixed",
            "Opisuje silniki TDI oraz TSI i ich typowe usterki.",
        ),
        make_result(
            "Oferta części",
            "https://allegro.pl/oferta/czesci",
            "Części samochodowe Volkswagen Passat.",
        ),
    ]


def test_detect_fuel_type():
    assert detect_fuel_type("Volkswagen Passat 2.0 TDI") == "diesel"
    assert detect_fuel_type("Volkswagen Golf 1.4 TSI") == "petrol"
    assert detect_fuel_type("Silnik TDI i TSI") == "mixed"
    assert detect_fuel_type("Samochód traci moc") == "unknown"


def test_detect_vehicle():
    makes, models = detect_vehicle("Volkswagen Passat B7 2.0 TDI")

    assert "volkswagen" in makes
    assert "passat" in models


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Volkswagen Passat B7 2.0 TDI", {"passat": {"B7"}}),
        ("Passat B5 1.9 TDI", {"passat": {"B5"}}),
        ("Opel Corsa D 1.3 CDTI", {"corsa": {"D"}}),
        ("Volkswagen Golf MK6 2.0 TDI", {"golf": {"6"}}),
    ],
)
def test_detect_generations(text, expected):
    assert detect_generations(text) == expected


def test_detect_engine_codes():
    assert "CBAB" in detect_engine_codes("Passat 2.0 TDI (CBAB)")
    assert "CFFB" in detect_engine_codes("Silnik: CFFB")
    assert detect_engine_codes("Samochód traci moc") == set()


def test_extract_dtc():
    assert extract_dtc("Błąd P0299 oraz U0100") == {"P0299", "U0100"}


def test_filter_passat_results(passat_results):
    """Sprawdza filtrowanie źródeł dla Passata B7."""
    data = make_retrieved_data(passat_results)

    result = filter_tavily_results(
        data,
        "Volkswagen Passat B7 2.0 TDI CBAB, traci moc, P0299",
    )

    assert "search_dtc_tool" in result
    assert "search_knowledge_tool" in result

    assert "ŹRÓDŁA DOPASOWANE" in result
    assert "passat-b7" in result

    # Passat B5 nie może zostać dopasowany do Passata B7.
    assert "passat-b5" not in result

    # Audi i silnik benzynowy nie pasują do zapytania.
    assert "audi-a4" not in result
    assert "passat-tsi" not in result

    # Ogólny opis kodu P0299 może być przydatny.
    assert "ŹRÓDŁA OGÓLNE" in result
    assert "dtc-p0299" in result

    # Wyniki mieszane są oznaczone jako niepotwierdzone.
    assert "ŹRÓDŁA MIESZANE - NIEPOTWIERDZONE" in result
    assert "example.com/mixed" in result

    # Zablokowana domena nie może trafić do wyniku.
    assert "allegro.pl" not in result


def test_filter_accepts_corsa_generation():
    results = [
        make_result(
            "Opel Corsa D 1.3 CDTI",
            "https://example.com/corsa-d",
            "Opel Corsa D z silnikiem 1.3 CDTI.",
        ),
        make_result(
            "Opel Corsa C",
            "https://example.com/corsa-c",
            "Opel Corsa C z silnikiem 1.3 CDTI.",
        ),
    ]

    result = filter_tavily_results(
        make_retrieved_data(results),
        "Opel Corsa D 1.3 CDTI",
    )

    assert "corsa-d" in result
    assert "corsa-c" not in result


def test_filter_accepts_general_dtc_without_vehicle():
    results = [
        make_result(
            "Kod błędu P0299",
            "https://example.com/p0299",
            "P0299 oznacza zbyt niskie ciśnienie doładowania.",
        ),
        make_result(
            "Kod błędu P0300",
            "https://example.com/p0300",
            "P0300 oznacza losowe wypadanie zapłonów.",
        ),
    ]

    result = filter_tavily_results(
        make_retrieved_data(results),
        "Samochód zgłasza błąd P0299",
    )

    assert "ŹRÓDŁA OGÓLNE" in result
    assert "example.com/p0299" in result
    assert "example.com/p0300" not in result


def test_filter_preserves_other_tool_data():
    result = filter_tavily_results(
        make_retrieved_data([]),
        "Volkswagen Passat B7 2.0 TDI",
    )

    assert "search_dtc_tool" in result
    assert "search_knowledge_tool" in result


def test_filter_rejects_invalid_url():
    results = [
        make_result(
            "Passat B7 TDI",
            "ftp://example.com/passat",
            "Volkswagen Passat B7 2.0 TDI.",
        ),
    ]

    result = filter_tavily_results(
        make_retrieved_data(results),
        "Volkswagen Passat B7 2.0 TDI",
    )

    assert "example.com/passat" not in result


def test_filter_unknown_fuel_as_general():
    results = [
        make_result(
            "VW Passat 2.0T P0299",
            "https://example.com/passat",
            "P0299 turbo underboost.",
        ),
    ]

    result = filter_tavily_results(
        make_retrieved_data(results),
        "Volkswagen Passat B7 2.0 TDI P0299",
    )

    assert "ŹRÓDŁA OGÓLNE" in result
    assert "example.com/passat" in result
    assert "ŹRÓDŁA DOPASOWANE" not in result