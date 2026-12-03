from src.ai_assistant.retriever import KnowledgeRetriever
from src.config import KNOWLEDGE_BASE_DIR, MODELS_DIR


def main():
    print("=" * 65)
    print("EMERGING CYBER - KNOWLEDGE BASE BUILDER")
    print("=" * 65)

    retriever = KnowledgeRetriever.build(
        knowledge_directory=KNOWLEDGE_BASE_DIR,
    )

    output_directory = MODELS_DIR / "knowledge_base"

    retriever.save(output_directory)

    total_chunks = retriever.vector_store.index.ntotal

    print(f"\nDocuments indexed: {len(set(item['source'] for item in retriever.vector_store.metadata))}")
    print(f"Knowledge chunks: {total_chunks}")
    print(f"Embedding dimensions: {retriever.vector_store.index.d}")
    print(f"Saved index: {output_directory.resolve()}")

    print("\nKnowledge base built successfully.")


if __name__ == "__main__":
    main()