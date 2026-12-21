
from unittest.mock import patch

from langchain_core.documents import Document

from diagnostics.rag import (
    search_knowledge_with_scores,
    search_knowledge_tool,
)


def test_search_knowledge_with_relevance_scores():
    document = Document(
        page_content="Zużyte klocki hamulcowe mogą powodować piszczenie.",
        metadata={
            "source": "brakes.md",
            "section": "Piszczenie podczas hamowania"
        }
    )

    with patch(
        "diagnostics.rag.get_vector_store"
    ) as mock_vector_store:

        mock_vector_store.return_value.similarity_search_with_relevance_scores.return_value = [
            (document, 0.85)
        ]

        results = search_knowledge_with_scores(
            "Piszczenie podczas hamowania"
        )

    assert len(results) == 1
    assert results[0][0].page_content == document.page_content
    assert results[0][1] == 0.85


def test_search_knowledge_tool_returns_relevance():
    document = Document(
        page_content="Zużyte klocki hamulcowe.",
        metadata={
            "source": "brakes.md",
            "section": "Piszczenie podczas hamowania"
        }
    )

    with patch(
        "diagnostics.rag.search_knowledge_with_scores",
        return_value=[(document, 0.85)]
    ):
        result = search_knowledge_tool.invoke({
            "query": "Piszczenie podczas hamowania"
        })

    assert "Trafność: 0.85" in result
    assert "brakes.md" in result


def test_search_knowledge_tool_rejects_weak_results():
    with patch(
        "diagnostics.rag.search_knowledge_with_scores",
        return_value=[]
    ):
        result = search_knowledge_tool.invoke({
            "query": "Nieznany problem samochodowy"
        })

    assert "Nie znaleziono wystarczająco dopasowanych informacji" in result

def test_search_knowledge_accepts_result_at_threshold():
    document = Document(
        page_content="Możliwa przyczyna utraty mocy.",
        metadata={
            "source": "engine.md",
            "section": "Utrata mocy"
        }
    )

    with patch(
        "diagnostics.rag.get_vector_store"
    ) as mock_vector_store:

        mock_vector_store.return_value.similarity_search_with_relevance_scores.return_value = [
            (document, 0.45)
        ]

        results = search_knowledge_with_scores(
            "Samochód traci moc"
        )

    assert len(results) == 1
    assert results[0][1] == 0.45