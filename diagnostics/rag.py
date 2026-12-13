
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
    Dzieli dokumenty na mniejsze fragmenty.

    Args:
        documents: Lista wczytanych dokumentów.

    Returns:
        Lista podzielonych fragmentów.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(documents)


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