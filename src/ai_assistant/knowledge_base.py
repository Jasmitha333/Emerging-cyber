from dataclasses import asdict, dataclass
from pathlib import Path
import re


SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


def chunk_text(text, chunk_size=900, overlap=150):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        limit = min(start + chunk_size, len(text))
        end = limit

        if limit < len(text):
            whitespace = list(re.finditer(r"\\s+", text[start:limit]))
            if whitespace:
                end = start + whitespace[-1].start()

        if end <= start:
            end = limit

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)
        while start < len(text) and text[start].isspace():
            start += 1

    return chunks


def load_documents(
    directory: str | Path,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[DocumentChunk]:
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {directory}"
        )

    documents = []

    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in files:
        text = path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        relative_source = str(path.relative_to(directory))

        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk in enumerate(chunks):
            documents.append(
                DocumentChunk(
                    chunk_id=f"{relative_source}:{index}",
                    source=relative_source,
                    text=chunk,
                )
            )

    return documents