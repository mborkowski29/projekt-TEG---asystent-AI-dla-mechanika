from ai.diagnostics_agent import run_diagnostics_agent

human_message = """
Volkswagen Passat B7 2.0 TDI.
Silnik traci moc podczas przyspieszania.
Pojawia się błąd P0299.
Wyszukaj w internecie polskie lub angielskie źródła
dotyczące typowych przyczyn tego błędu w tym modelu.
Podaj znalezione źródła i ich adresy URL.
"""

initial_diagnosis, retrieved_data = run_diagnostics_agent(
    human_message
)

print("\n========== INITIAL DIAGNOSIS ==========\n")
print(initial_diagnosis)

print("\n========== RETRIEVED DATA ==========\n")
print(retrieved_data)