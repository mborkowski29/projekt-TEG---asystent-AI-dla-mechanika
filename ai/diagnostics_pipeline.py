from ai.diagnostics_agent import run_diagnostics_agent
from ai.debate import run_debate
from ai.summarizer import run_summarizer

def run_diagnostics_pipeline(human_message: str) -> str:

    # Step 1 - initial diagnosis
    initial_diagnosis, retrieved_data = run_diagnostics_agent(
        human_message
    )

    # Step 2 - multi-model debate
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

    # Step 3 - final response
    final_response = run_summarizer(
        human_message,
        initial_diagnosis,
        retrieved_data,
        gpt_revision,
        claude_revision
    )

    return final_response

