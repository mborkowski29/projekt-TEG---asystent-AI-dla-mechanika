
from ai.diagnostics_agent import run_diagnostics_agent


message = "Podczas hamowania słyszę piszczenie. Co może być przyczyną i co powinienem sprawdzić?"

response = run_diagnostics_agent(message)

print("\nOdpowiedź agenta diagnostycznego:")
print(response)
