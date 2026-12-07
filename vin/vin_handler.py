
import re

from ai.vin_agent import run_vin_agent


def handle_vin(human_message: str) -> None:
    """
    Obsługuje zapytania użytkownika dotyczące numeru VIN.

    Args:
        human_message: Wiadomość użytkownika zawierająca pytanie o pojazd.
    """

    # numeru VIN w wiadomości użytkownika
    vin_match = re.search(r"\b[A-Za-z0-9]{17}\b", human_message)

    if vin_match:
        vin = vin_match.group()
        print(f"Znaleziono numer VIN: {vin}")
    else:
        vin = input("Nie znaleziono numeru VIN. Podaj numer VIN: ")

    result = run_vin_agent(f"Zdekoduj numer VIN: {vin}")

    print("\n========== WYNIK DEKODOWANIA VIN ==========")
    print(result)
    print("===========================================")
