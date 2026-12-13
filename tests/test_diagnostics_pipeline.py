from ai.diagnostics_pipeline import run_diagnostics_pipeline

human_message = """
Volkswagen Passat B7 2.0 TDI.
Silnik traci moc podczas przyspieszania.
Pojawia się błąd P0299.
"""

final_response = run_diagnostics_pipeline(human_message)

print("\n========== FINAL RESPONSE ==========\n")
print(final_response)