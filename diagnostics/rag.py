
import re
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCUMENTS_PATH = Path(__file__).resolve().parent / "documents"


def load_documents() -> list[Document]:
    """
    Wczytuje dokumenty Markdown z folderu diagnostycznego.

    Returns:
        Lista dokumentów zawierających treść i metadane.
    """

    documents = []

    for file_path in DOCUMENTS_PATH.glob("*.md"):
        content = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=content,
                metadata={"source": file_path.name}
            )
        )

    return documents



def split_documents(documents: list[Document]) -> list[Document]:
    """
    Dzieli dokumenty na fragmenty według sekcji Markdown.

    Każda sekcja diagnostyczna, np. utrata mocy lub nietypowe
    hałasy silnika, stanowi osobny fragment bazy wiedzy.
    """

    chunks = []

    for document in documents:
        sections = re.split(
            r"(?m)(?=^##\s+)",
            document.page_content
        )

        for section in sections:
            section = section.strip()

            if not section or section.startswith("# ") and not section.startswith("## "):
                continue

            # Pobranie nazwy sekcji z nagłówka Markdown.
            match = re.search(r"(?m)^##\s+(.+)$", section)

            section_name = (
                match.group(1).strip()
                if match
                else "Informacje ogólne"
            )

            chunks.append(
                Document(
                    page_content=section,
                    metadata={
                        **document.metadata,
                        "section": section_name
                    }
                )
            )

    return chunks



# do bazy
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "data" / "chroma_db"



def create_vector_store() -> Chroma:
    """
    Tworzy bazę wektorową na podstawie dokumentów diagnostycznych.

    Returns:
        Baza wektorowa ChromaDB.
    """

    documents = load_documents()
    chunks = split_documents(documents)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Usunięcie duplikatów
    vector_store = Chroma(
        collection_name="diagnostics",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_STORE_PATH)
    )

    vector_store.delete_collection()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="diagnostics",
        persist_directory=str(VECTOR_STORE_PATH)
    )

    return vector_store



def search_knowledge(query: str, k: int = 3) -> list[Document]:
    """
    Wyszukuje najbardziej pasujące fragmenty dokumentów diagnostycznych.

    Args:
        query: Pytanie lub opis problemu samochodowego.
        k: Liczba zwracanych fragmentów.

    Returns:
        Lista najlepiej dopasowanych fragmentów.
    """

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma(
        collection_name="diagnostics",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_STORE_PATH)
    )

    return vector_store.similarity_search(query, k=k)

@tool(parse_docstring=True)
def search_knowledge_tool(query: str) -> str:
    """
    Wyszukuje informacje o objawach i możliwych usterkach samochodu
    w dokumentach diagnostycznych.

    Args:
        query: Opis problemu lub objawów występujących w samochodzie.
    """

    results = search_knowledge(query)

    if not results:
        return "Nie znaleziono pasujących informacji w bazie wiedzy."

    output = []

    for result in results:
        output.append(
            f"Źródło: {result.metadata['source']}\n"
            f"Treść: {result.page_content}"
        )

    return "\n\n".join(output)