
from diagnostics.knowledge_base import search_dtc_code

results = search_dtc_code("P0420", "AUDI")

print("Wyniki dla Audi:")
for result in results:
    print(result)

results = search_dtc_code("P0420")

print("\nWyniki ogólne:")
for result in results:
    print(result)

results = search_dtc_code("P9999", "AUDI")

print("\nWyniki dla nieznanego kodu:")
if results:
    for result in results:
        print(result)
else:
    print("Nie znaleziono kodu w bazie danych.")


from diagnostics.knowledge_base import search_dtc_tool


# Bezpośrednie wywołanie narzędzia
result = search_dtc_tool.invoke({
    "code": "P0420",
    "manufacturer": "AUDI"
})

print("\nWynik narzędzia DTC:")
print(result)


# Test filtrowania producenta
results = search_dtc_code("P0171", "AUDI")

manufacturers = {result["manufacturer"] for result in results}

assert manufacturers == {"AUDI", "GENERIC"}

print("\nTest filtrowania producentów: OK")
