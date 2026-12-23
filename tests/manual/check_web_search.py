
from diagnostics.web_search import web_search_tool


def test_web_search():
    """Testuje wyszukiwanie informacji o usterce samochodu."""

    results = web_search_tool.invoke({
        "query": "typowe przyczyny błędu P0420 w samochodzie. Szukaj wyłącznie polskich lub angielskich źródeł."
    })

    print("\nWyniki wyszukiwania Tavily:")
    print(results)

    assert results, "Wyszukiwarka nie zwróciła żadnych wyników."


if __name__ == "__main__":
    test_web_search()
