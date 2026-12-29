
from ai.diagnostics_agent import SYSTEM_PROMPT
from ai.debate import (
    initial_analysis_prompt,
    peer_review_prompt,
    revision_prompt
)
from ai.summarizer import summarizer_prompt


def test_diagnostics_agent_prompt_contains_diagnostic_process():
    """Sprawdza, czy agent ma kompletny proces diagnostyczny."""

    prompt = SYSTEM_PROMPT.lower()

    assert "historia napraw" in prompt
    assert "kody dtc" in prompt
    assert "objawy" in prompt
    assert "hipotez" in prompt
    assert "kolejność diagnostyki" in prompt
    assert "brakuje kluczowych informacji" in prompt


def test_initial_analysis_prompt_checks_symptoms_and_dtc():
    """Sprawdza, czy pierwsza analiza łączy objawy z kodami DTC."""

    prompt = initial_analysis_prompt.lower()

    assert "kody dtc" in prompt
    assert "objawami" in prompt
    assert "wcześniejsze naprawy" in prompt
    assert "kolejność" in prompt


def test_peer_review_prompt_checks_diagnostic_quality():
    """Sprawdza, czy recenzja kontroluje najważniejsze elementy diagnozy."""

    prompt = peer_review_prompt.lower()

    assert "historia napraw" in prompt
    assert "hipotez" in prompt
    assert "kolejność diagnostyki" in prompt
    assert "bezpieczeństwo" in prompt


def test_revision_prompt_includes_review_and_correction():
    """Sprawdza, czy rewizja uwzględnia uwagi drugiego modelu."""

    prompt = revision_prompt.lower()

    assert "recenzj" in prompt
    assert "popraw błędy" in prompt
    assert "fakty od hipotez" in prompt
    assert "kolejność dalszej diagnostyki" in prompt


def test_summarizer_prompt_contains_final_diagnostic_sections():
    """Sprawdza, czy końcowa odpowiedź zawiera wszystkie wymagane sekcje."""

    prompt = summarizer_prompt.lower()

    assert "potwierdzone informacje" in prompt
    assert "możliwe przyczyny" in prompt
    assert "brakujące informacje" in prompt
    assert "zalecana kolejność diagnostyki" in prompt
    assert "bezpieczeństwo dalszej jazdy" in prompt
    assert "podsumowanie" in prompt


def test_summarizer_prompt_selects_model_for_further_conversation():
    """Sprawdza, czy summarizer nadal wybiera model do dalszej rozmowy."""

    prompt = summarizer_prompt.lower()

    assert "wybór modelu do dalszej rozmowy" in prompt
    assert "gpt albo claude" in prompt
