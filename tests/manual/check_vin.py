
from vin.vin_decoder import decode_vin


# Przykładowy numer VIN samochodu Honda
test_vin = "1HGCM82633A004352"

# Wywołanie dekodera VIN
result = decode_vin(test_vin)

# Wyświetlenie wyniku
print("Wynik dekodowania VIN:")
print(result)




# Test niepoprawnego VIN
invalid_vin = "12345"

result = decode_vin(invalid_vin)

print("\nWynik testu niepoprawnego VIN:")
print(result)

# Test niedozwolonych znakow
invalid_characters_vin = "1HGCM82633A00435I"

result = decode_vin(invalid_characters_vin)

print("\nWynik testu niedozwolonych znaków:")
print(result)


# Test VIN w niewłaściwym formacie
result = decode_vin("AAAAAAAAAAAAAAAAA")

print("\nWynik testu nierozpoznanego VIN:")
print(result)

assert "error" in result