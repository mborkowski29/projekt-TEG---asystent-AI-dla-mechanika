
import sqlite3
from langchain.tools import tool

DATABASE_PATH = "diagnostics/data/dtc_codes.db"


def search_dtc_code(code: str, manufacturer: str = None) -> list:
    """
    Wyszukuje kod usterki w bazie danych DTC.

    Args:
        code: Kod błędu OBD2.
        manufacturer: Producent samochodu, np. AUDI.

    Returns:
        Lista znalezionych rekordów.
    """

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    try:
        cursor = connection.cursor()

        if manufacturer:
            cursor.execute("""
                SELECT code, manufacturer, description, type, is_generic
                FROM dtc_definitions
                WHERE code = ?
                ORDER BY
                    CASE WHEN manufacturer = ? THEN 0
                         WHEN manufacturer = 'GENERIC' THEN 1
                         ELSE 2
                    END
            """, (code.upper(), manufacturer.upper()))
        else:
            cursor.execute("""
                SELECT code, manufacturer, description, type, is_generic
                FROM dtc_definitions
                WHERE code = ?
                ORDER BY is_generic DESC
            """, (code.upper(),))

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


@tool(parse_docstring=True)
def search_dtc_tool(code: str, manufacturer: str = "") -> str:
    """
    Wyszukuje kod błędu OBD2 w bazie danych.

    Args:
        code: Kod błędu, np. P0420.
        manufacturer: Marka samochodu, np. AUDI.
    """

    results = search_dtc_code(code, manufacturer or None)

    if not results:
        return f"Nie znaleziono kodu {code} w bazie danych."

    output = []

    for result in results:
        output.append(
            f"Kod: {result['code']}\n"
            f"Producent: {result['manufacturer']}\n"
            f"Opis: {result['description']}\n"
            f"Kod ogólny: {bool(result['is_generic'])}"
        )

    return "\n\n".join(output)
