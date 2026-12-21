
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

DOCUMENTS_PATH = Path(__file__).resolve().parent / "documents"
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "data" / "chroma_db"

# Początkowy próg trafności wyników RAG.
MIN_RAG_RELEVANCE = 0.45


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
    Dzieli dokumenty według sekcji diagnostycznych Markdown.
    """
    chunks = []

    for document in documents:
        sections = re.split(
            r"(?m)(?=^##\s+)",
            document.page_content
        )

        for section in sections:
            section = section.strip()

            if not section or (
                section.startswith("# ")
                and not section.startswith("## ")
            ):
                continue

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

    # Odbudowanie kolekcji na podstawie aktualnych dokumentów.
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


def get_vector_store() -> Chroma:
    """
    Otwiera istniejącą bazę wektorową.
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    return Chroma(
        collection_name="diagnostics",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_STORE_PATH)
    )


def search_knowledge_with_scores(
    query: str,
    k: int = 3
) -> list[tuple[Document, float]]:
    """
    Wyszukuje fragmenty dokumentów i ocenia ich trafność.

    Args:
        query: Opis problemu samochodowego.
        k: Maksymalna liczba zwracanych fragmentów.

    Returns:
        Lista dokumentów wraz z oceną trafności.
    """
    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_relevance_scores(
        query,
        k=k
    )

    # Odrzucenie fragmentów o zbyt niskiej trafności.
    return [
        (document, float(score))
        for document, score in results
        if score >= MIN_RAG_RELEVANCE
    ]


def search_knowledge(query: str, k: int = 3) -> list[Document]:
    """
    Wyszukuje najlepiej dopasowane fragmenty dokumentów.

    Zachowuje dotychczasowy interfejs funkcji.
    """
    return [
        document
        for document, _ in search_knowledge_with_scores(query, k)
    ]


@tool(parse_docstring=True)
def search_knowledge_tool(query: str) -> str:
    """
    Wyszukuje informacje o objawach i możliwych usterkach samochodu
    w dokumentach diagnostycznych.

    Args:
        query: Opis problemu lub objawów występujących w samochodzie.
    """
    results = search_knowledge_with_scores(query)

    if not results:
        return (
            "Nie znaleziono wystarczająco dopasowanych informacji "
            "w lokalnej bazie wiedzy."
        )

    output = []

    for document, score in results:
        output.append(
            f"Źródło: {document.metadata.get('source', 'Nieznane')}\n"
            f"Sekcja: {document.metadata.get('section', 'Nieznana')}\n"
            f"Trafność: {score:.2f}\n"
            f"Treść: {document.page_content}"
        )

    return "\n\n".join(output)
