from vin.vin_handler import handle_vin

messages = [
    "Sprawdź samochód o numerze VIN 1HGCM82633A004352",
    "Chcę sprawdzić mój samochód po VIN",
    "Rozkoduj VIN 12345",
    "Rozkoduj VIN 1HGCM82633A00435I",
    "Jaki silnik ma samochód o VIN 1HGCM82633A004352?"
]

for message in messages:
    print("\n========== USER ==========")
    print(message)

    print("\n========== VIN AGENT ==========")
    print(handle_vin(message))