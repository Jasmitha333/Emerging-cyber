import numpy as np
import pytest

from src.ai_assistant.knowledge_base import (
    chunk_text,
    load_documents,
)
from src.ai_assistant.vector_store import FaissVectorStore


def test_chunk_text_returns_chunks():
    text = "network behaviour " * 100

    chunks = chunk_text(text, chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(chunks)


def test_chunk_text_empty_input():
    assert chunk_text("   ") == []


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=10)


def test_load_documents(tmp_path):
    (tmp_path / "first.md").write_text(
        "Network behaviour analysis.",
        encoding="utf-8",
    )

    (tmp_path / "second.txt").write_text(
        "Unsupervised anomaly detection.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 2
    assert {item.source for item in documents} == {
        "first.md",
        "second.txt",
    }


def test_load_documents_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_faiss_add_and_search():
    store = FaissVectorStore(dimension=3)

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    metadata = [
        {"source": "network.md", "text": "network traffic"},
        {"source": "anomaly.md", "text": "anomaly detection"},
    ]

    store.add(vectors, metadata)

    results = store.search(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["source"] == "network.md"
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_faiss_rejects_dimension_mismatch():
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add(
            np.array([[1.0, 0.0]], dtype=np.float32),
            [{"source": "test.md"}],
        )


def test_faiss_save_and_load(tmp_path):
    store = FaissVectorStore(dimension=3)

    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        [{"source": "test.md", "text": "network traffic"}],
    )

    store.save(tmp_path)

    loaded = FaissVectorStore.load(tmp_path)

    assert loaded.index.ntotal == 1
    assert loaded.metadata[0]["source"] == "test.md"


def test_faiss_empty_search():
    store = FaissVectorStore(dimension=3)

    assert store.search(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    ) == []