
import json

from diagnostics.source_filter import filter_tavily_results


sample_results = {
    "results": [
        {
            "title": "Passat low boost issue P0299",
            "url": "https://example.com/passat-cbab",
            "content": "2009 Passat 2.0 CR TDI (CBAB) with a low boost issue."
        },
        {
            "title": "2013 VW Passat TDI P0299 Turbo Underboost",
            "url": "https://example.com/passat-tdi",
            "content": "2013 Volkswagen Passat TDI with error P0299."
        },
        {
            "title": "Audi A4 2.0 TDI P0299",
            "url": "https://example.com/audi-tdi",
            "content": "Audi 2.0 TDI with P0299 underboost."
        },
        {
            "title": "Ross-Tech Wiki P0299",
            "url": "https://example.com/ross-tech",
            "content": "General description of P0299. Includes information about TSI and TDI."
        },
                {
            "title": "P0299 on 2006-2010 Volkswagen Passat 2.0T: Turbo Underboost Causes and Fixes",
            "url": "https://www.go-parts.com/garage/obd-p0299-volkswagen-passat-2006-2010-2-0t",
            "content": "On the 2006-2010 VW Passat 2.0T, code P0299 is caused by a failed diverter valve, PCV valve or turbo wastegate."
        },
        {
            "title": "2.0 FSI P0299 code and no boost",
            "url": "https://example.com/fsi",
            "content": "Gasoline 2.0 FSI engine with P0299."
        },
        {
            "title": "2.0 TDI common problems",
            "url": "https://example.com/tdi-problems",
            "content": "Common problems in 2.0 TDI engines."
        }
    ]
}

retrieved_data = (
    "Tool: search_dtc_tool\n"
    "Data: Kod P0299 - Turbocharger Underboost\n\n"
    "Tool: search_knowledge_tool\n"
    "Data: Możliwe przyczyny niedoładowania turbosprężarki.\n\n"
    "Tool: tavily_search\n"
    "Data: " + json.dumps(sample_results)
)

human_message = """
Volkswagen Passat B7 2.0 TDI.
Silnik traci moc podczas przyspieszania.
Pojawia się błąd P0299.
"""

result = filter_tavily_results(retrieved_data, human_message)

print(result)

assert "search_dtc_tool" in result
assert "search_knowledge_tool" in result

assert "ŹRÓDŁA DOPASOWANE:" in result
assert "passat-cbab" in result
assert "passat-tdi" in result

assert "ŹRÓDŁA OGÓLNE:" in result
assert "tdi-problems" in result

assert "ŹRÓDŁA MIESZANE - NIEPOTWIERDZONE:" not in result
assert "ross-tech" not in result

assert "audi-tdi" not in result
assert "example.com/fsi" not in result
assert "go-parts.com" not in result

print("\nWSZYSTKIE TESTY ZAKOŃCZONE POMYŚLNIE.")