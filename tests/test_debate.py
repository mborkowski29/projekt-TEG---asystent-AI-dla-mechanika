from ai.debate import run_debate
from ai.summarizer import run_summarizer


human_message = """
Volkswagen Passat B7 2.0 TDI.
Silnik traci moc podczas przyspieszania.
Pojawia się błąd P0299.
"""

initial_diagnosis = """
Prawdopodobnie uszkodzona turbosprężarka.
Zalecana wymiana turbosprężarki.
"""

retrieved_data = """
P0299 - zbyt niskie ciśnienie doładowania.

Możliwe przyczyny:
- Nieszczelność układu dolotowego.
- Uszkodzenie turbosprężarki.
- Problem ze sterowaniem turbosprężarką.
- Nieprawidłowy odczyt czujnika ciśnienia doładowania.
"""

(
    gpt_analysis,
    claude_analysis,
    gpt_review,
    claude_review,
    gpt_revision,
    claude_revision
) = run_debate(
    human_message,
    initial_diagnosis,
    retrieved_data
)

print("\n========== GPT ANALYSIS ==========\n")
print(gpt_analysis)

print("\n========== CLAUDE ANALYSIS ==========\n")
print(claude_analysis)

print("\n========== GPT REVIEW OF CLAUDE ==========\n")
print(gpt_review)

print("\n========== CLAUDE REVIEW OF GPT ==========\n")
print(claude_review)

print("\n========== GPT REVISED ANALYSIS ==========\n")
print(gpt_revision)

print("\n========== CLAUDE REVISED ANALYSIS ==========\n")
print(claude_revision)

final_response = run_summarizer(
    human_message,
    initial_diagnosis,
    retrieved_data,
    gpt_revision,
    claude_revision
)

print("\n========== FINAL RESPONSE ==========\n")
print(final_response)