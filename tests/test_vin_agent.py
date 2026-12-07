from ai.vin_agent import run_vin_agent

message = "Sprawdź samochód o numerze VIN 1HGCM82633A004352"

result = run_vin_agent(message)

print("\nOdpowiedź agenta VIN:")
print(result)
