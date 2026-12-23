from diagnostics.knowledge_base import search_dtc_code, search_dtc_tool


def test_dtc_manufacturer_filter():
    results = search_dtc_code("P0171", "AUDI")

    manufacturers = {result["manufacturer"] for result in results}

    assert manufacturers == {"AUDI", "GENERIC"}
    assert results[0]["manufacturer"] == "AUDI"


def test_dtc_without_manufacturer():
    results = search_dtc_code("P0171")

    assert len(results) > 0
    assert results[0]["is_generic"] == 1


def test_dtc_unknown_manufacturer():
    results = search_dtc_code("P0171", "UNKNOWN")

    assert len(results) > 0
    assert all(result["manufacturer"] == "GENERIC" for result in results)


def test_dtc_lowercase():
    assert search_dtc_code("p0171", "audi") == search_dtc_code("P0171", "AUDI")


def test_unknown_dtc():
    assert search_dtc_code("P9999") == []


def test_dtc_tool():
    result = search_dtc_tool.invoke({
        "code": "P0171",
        "manufacturer": "AUDI"
    })

    assert "Kod: P0171" in result
    assert "Producent: AUDI" in result
    assert "Producent: GENERIC" in result
    assert "Producent: BUICK" not in result