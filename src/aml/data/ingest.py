"""Load documents from disk and split them into retrievable chunks."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """A piece of a source document that can be embedded and retrieved."""

    doc_id: str
    text: str


def split_into_chunks(text: str, max_chars: int = 500) -> list[str]:
    """Group paragraphs (separated by blank lines) into chunks of at most `max_chars`.

    A single paragraph longer than `max_chars` is kept whole rather than cut
    mid-sentence, so chunks never lose meaning at the boundary.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def load_chunks(docs_dir: Path, max_chars: int = 500) -> list[Chunk]:
    """Read every Markdown file in `docs_dir` and return its chunks."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for piece in split_into_chunks(text, max_chars=max_chars):
            chunks.append(Chunk(doc_id=path.stem, text=piece))
    return chunks
