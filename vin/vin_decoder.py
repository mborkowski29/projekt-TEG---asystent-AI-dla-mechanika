
import httpx
from langchain_core.tools import tool


VIN_API_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues"


def decode_vin(vin: str) -> dict:
    """
    Dekoduje numer VIN pojazdu za pomocą API NHTSA.

    Args:
        vin: 17-znakowy numer identyfikacyjny pojazdu.

    Returns:
        Słownik zawierający odczytane informacje o pojeździe.
    """

    vin = vin.strip().upper()

    # Validate VIN length
    if len(vin) != 17:
        return {"error": "Numer VIN musi mieć dokładnie 17 znaków"}

    # Validate VIN characters
    if any(char not in "0123456789ABCDEFGHJKLMNPRSTUVWXYZ" for char in vin):
        return {"error": "Numer VIN ma niedozwolone znaki"}

    try:
        response = httpx.get(
            f"{VIN_API_URL}/{vin}",
            params={"format": "json"},
            timeout=15,
        )

        response.raise_for_status()

        data = response.json()
        results = data.get("Results", [])

        if not results:
            return {"error": "Nie znaleziono informacji o pojezdzie"}

        vehicle = results[0]

        fields = {
            "Make": "Marka",
            "Model": "Model",
            "ModelYear": "Rok modelowy",
            "BodyClass": "Typ nadwozia",
            "VehicleType": "Typ pojazdu",
            "EngineCylinders": "Liczba cylindrów",
            "DisplacementL": "Pojemność silnika (l)",
            "FuelTypePrimary": "Rodzaj paliwa",
            "PlantCountry": "Kraj produkcji",
        }

        decoded_data = {
            "VIN": vin,
            "Dane pojazdu": {
                label: vehicle.get(key)
                for key, label in fields.items()
                if vehicle.get(key)
            },
        }

        if not decoded_data["Dane pojazdu"]:
            return {"error": "Nie udało się zdekodować numeru VIN. Sprawdź jego poprawność."}
        
        return decoded_data

    except httpx.HTTPError as error:
        return {"error": f"Błąd komunikacji z API VIN: {error}"}

    except (ValueError, KeyError) as error:
        return {"error": f"Błąd przetwarzania odpowiedzi API: {error}"}


@tool(parse_docstring=True)
def decode_vin_tool(vin: str) -> str:
    """
    Dekoduje numer VIN i zwraca podstawowe informacje o pojeździe.

    Args:
        vin: 17-znakowy numer identyfikacyjny pojazdu.
    """

    result = decode_vin(vin)
    return str(result)
