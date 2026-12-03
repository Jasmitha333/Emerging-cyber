from pathlib import Path

from src.ai_assistant.knowledge_base import load_documents
from src.ai_assistant.vector_store import (
    FaissVectorStore,
    SentenceTransformerEncoder,
)


class KnowledgeRetriever:
    def __init__(
        self,
        encoder: SentenceTransformerEncoder,
        vector_store: FaissVectorStore,
    ):
        self.encoder = encoder
        self.vector_store = vector_store

    @classmethod
    def build(
        cls,
        knowledge_directory: str | Path,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        documents = load_documents(knowledge_directory)

        if not documents:
            raise ValueError("No knowledge documents were found.")

        encoder = SentenceTransformerEncoder(model_name)

        texts = [document.text for document in documents]

        vectors = encoder.encode(texts)

        metadata = [
            {
                "chunk_id": document.chunk_id,
                "source": document.source,
                "text": document.text,
            }
            for document in documents
        ]

        vector_store = FaissVectorStore(
            dimension=vectors.shape[1]
        )

        vector_store.add(vectors, metadata)

        return cls(encoder, vector_store)

    @classmethod
    def load(
        cls,
        index_directory: str | Path,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        encoder = SentenceTransformerEncoder(model_name)

        vector_store = FaissVectorStore.load(index_directory)

        return cls(encoder, vector_store)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_vector = self.encoder.encode([query.strip()])

        return self.vector_store.search(
            query_vector,
            top_k=top_k,
        )

    def save(self, directory: str | Path) -> None:
        self.vector_store.save(directory)