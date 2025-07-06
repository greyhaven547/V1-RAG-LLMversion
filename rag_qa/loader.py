"""Document loading from multiple file formats."""
from pathlib import Path
from typing import List, NamedTuple

from pypdf import PdfReader


class Document(NamedTuple):
    """Represents a loaded document with source metadata."""
    text: str
    source: str
    metadata: dict


def load_text(path: Path) -> Document:
    """Load a plain text or markdown file."""
    text = path.read_text(encoding="utf-8")
    return Document(text=text, source=str(path), metadata={"type": path.suffix.lstrip(".")})


def load_pdf(path: Path) -> Document:
    """Extract text from a PDF file."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    full_text = "\n\n".join(pages)
    return Document(
        text=full_text,
        source=str(path),
        metadata={"type": "pdf", "num_pages": len(reader.pages)},
    )


def load_document(path: Path) -> Document:
    """Auto-detect file type and load accordingly."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_directory(directory: Path, recursive: bool = True) -> List[Document]:
    """Load all supported documents from a directory."""
    pattern = "**/*" if recursive else "*"
    supported = {".pdf", ".txt", ".md", ".markdown"}
    docs = []
    for path in directory.glob(pattern):
        if path.is_file() and path.suffix.lower() in supported:
            try:
                docs.append(load_document(path))
            except Exception as e:
                print(f"Skipping {path}: {e}")
    return docs
