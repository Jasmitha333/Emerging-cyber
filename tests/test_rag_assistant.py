from types import SimpleNamespace

import pytest

import src.ai_assistant.rag_assistant as rag_module
from src.ai_assistant.rag_assistant import RAGAssistant


class MockRetriever:
    def retrieve(self, query, top_k=5):
        return [
            {
                "source": "unsupervised_analysis.md",
                "chunk_id": "unsupervised_analysis.md:0",
                "similarity": 0.85,
                "text": "Isolation Forest identifies unusual observations.",
            }
        ][:top_k]


class MockLLMClient:
    def __init__(self):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.called = False

    def create(self, **kwargs):
        self.called = True
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "Anomaly detection does not prove "
                            "malicious activity. [1]"
                        )
                    )
                )
            ]
        )


def test_prepare_investigation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")

    assistant = RAGAssistant(retriever=MockRetriever())
    result = assistant.prepare_investigation(
        "Explain Isolation Forest anomalies."
    )

    assert result["evidence_count"] == 1
    assert result["evidence"][0]["source"] == (
        "unsupervised_analysis.md"
    )


def test_empty_question_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")

    assistant = RAGAssistant(retriever=MockRetriever())

    with pytest.raises(ValueError):
        assistant.prepare_investigation("  ")


def test_retrieval_works_without_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assistant = RAGAssistant(retriever=MockRetriever())
    result = assistant.investigate(
        "Explain unusual network behaviour."
    )

    assert result["generation_enabled"] is False
    assert result["answer"] is None
    assert result["evidence_count"] == 1


def test_generation_requires_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assistant = RAGAssistant(retriever=MockRetriever())
    investigation = assistant.prepare_investigation(
        "Explain anomalies."
    )

    with pytest.raises(RuntimeError, match="No LLM client"):
        assistant.generate_answer(investigation)


def test_llm_generation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")

    client = MockLLMClient()
    assistant = RAGAssistant(
        retriever=MockRetriever(),
        client=client,
    )

    result = assistant.investigate(
        "Explain Isolation Forest anomalies."
    )

    assert client.called is True
    assert result["generation_enabled"] is True
    assert "[1]" in result["answer"]


def test_empty_evidence_does_not_generate(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")

    class EmptyRetriever:
        def retrieve(self, query, top_k=5):
            return []

    client = MockLLMClient()
    assistant = RAGAssistant(
        retriever=EmptyRetriever(),
        client=client,
    )

    result = assistant.investigate("Unknown behaviour")

    assert result["evidence_count"] == 0
    assert result["answer"] is None
    assert client.called is False


def test_ollama_configuration(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434/v1",
    )
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")

    captured = {}

    def mock_openai(**kwargs):
        captured.update(kwargs)
        return MockLLMClient()

    monkeypatch.setattr(rag_module, "OpenAI", mock_openai)

    assistant = RAGAssistant(retriever=MockRetriever())

    assert assistant.client is not None
    assert assistant.model == "qwen2.5:3b"
    assert captured["base_url"] == "http://localhost:11434/v1"
    assert captured["api_key"] == "ollama"