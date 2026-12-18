from diagnostics.rag import create_vector_store

print("Tworzenie bazy wiedzy...")

vector_store = create_vector_store()

print("Baza wiedzy została utworzona.")
print("Liczba zapisanych fragmentów:", vector_store._collection.count())