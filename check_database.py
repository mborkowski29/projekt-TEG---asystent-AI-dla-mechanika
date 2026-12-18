
import sqlite3

conn = sqlite3.connect("diagnostics/data/dtc_codes.db")
cursor = conn.cursor()

cursor.execute("""
    SELECT code, manufacturer, description, type, is_generic
    FROM dtc_definitions
    WHERE code = 'P0420'
""")

records = cursor.fetchall()

print("Wyniki wyszukiwania:")
for record in records:
    print(record)

conn.close()
