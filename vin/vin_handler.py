from ai.vin_agent import run_vin_agent


def handle_vin(human_message: str) -> str:
    """
    Obsługuje zapytania użytkownika dotyczące numeru VIN.

    Args:
        human_message: Wiadomość użytkownika zawierająca pytanie o pojazd.

    Returns:
        Odpowiedź agenta VIN.
    """

    return run_vin_agent(human_message)