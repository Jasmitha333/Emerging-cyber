import argparse
from pathlib import Path

from src.ai_assistant.rag_assistant import RAGAssistant
from src.ai_assistant.retriever import KnowledgeRetriever
from src.config import MODELS_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Emerging Cyber RAG Investigation Assistant"
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Cybersecurity investigation question.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of knowledge chunks to retrieve.",
    )

    args = parser.parse_args()

    index_directory = MODELS_DIR / "knowledge_base"

    if not (
        index_directory / "knowledge_base.faiss"
    ).exists():
        raise FileNotFoundError(
            "Knowledge-base index not found. "
            "Build it using: python -m src.ai_assistant.run_knowledge_base"
        )

    retriever = KnowledgeRetriever.load(index_directory)

    assistant = RAGAssistant(retriever)

    result = assistant.investigate(
        question=args.question,
        top_k=args.top_k,
    )

    print("\n" + "=" * 65)
    print("EMERGING CYBER - RAG INVESTIGATION ASSISTANT")
    print("=" * 65)

    print("\nQUESTION:")
    print(result["question"])

    print("\nRETRIEVED EVIDENCE:")
    print("-" * 65)

    for item in result["evidence"]:
        print(f"\n[{item['reference']}] {item['source']}")
        print(f"Similarity: {item['similarity']:.4f}")
        print(item["text"])

    print("\n" + "=" * 65)

    if result["answer"]:
        print("AI INVESTIGATION")
        print("=" * 65)
        print(result["answer"])
    else:
        print("Evidence retrieval completed.")
        print("LLM generation is disabled.")
        print("Configure OPENAI_API_KEY to enable AI investigation.")

    print("\nNOTE: Retrieved similarity is not a maliciousness probability.")


if __name__ == "__main__":
    main()