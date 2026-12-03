import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class SentenceTransformerEncoder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot encode an empty list.")

        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(vectors, dtype=np.float32)


class FaissVectorStore:
    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.index = faiss.IndexFlatIP(dimension)
        self.metadata = []

    def add(
        self,
        vectors: np.ndarray,
        metadata: list[dict],
    ) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a two-dimensional array.")

        if len(vectors) != len(metadata):
            raise ValueError("Vectors and metadata lengths must match.")

        if vectors.shape[1] != self.index.d:
            raise ValueError("Embedding dimension mismatch.")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain non-finite values.")

        if not metadata:
            return

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Zero-length embeddings are not supported.")

        normalized = vectors / norms[:, None]

        self.index.add(
            np.ascontiguousarray(normalized, dtype=np.float32)
        )

        self.metadata.extend(metadata)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        if query_vector.shape != (1, self.index.d):
            raise ValueError("Query embedding dimension mismatch.")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query vector contains non-finite values.")

        norm = np.linalg.norm(query_vector)

        if norm == 0:
            raise ValueError("Query embedding cannot be zero.")

        query_vector = query_vector / norm

        scores, indices = self.index.search(
            np.ascontiguousarray(query_vector),
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            result = dict(self.metadata[int(index)])
            result["similarity"] = float(score)

            results.append(result)

        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "knowledge_base.faiss"),
        )

        with (directory / "knowledge_metadata.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                self.metadata,
                file,
                indent=2,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, directory: str | Path):
        directory = Path(directory)

        index_path = directory / "knowledge_base.faiss"
        metadata_path = directory / "knowledge_metadata.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "FAISS index or metadata file is missing."
            )

        instance = cls.__new__(cls)

        instance.index = faiss.read_index(str(index_path))

        with metadata_path.open(encoding="utf-8") as file:
            instance.metadata = json.load(file)

        if instance.index.ntotal != len(instance.metadata):
            raise ValueError(
                "FAISS index size does not match metadata size."
            )

        return instance