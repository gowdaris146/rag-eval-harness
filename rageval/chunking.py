"""Splitting corpus documents into chunks.

Three strategies are provided so the experiment can compare them:
  - fixed:     cut into equal-size character windows
  - overlap:   fixed windows that share text at their boundaries
  - paragraph: split on blank lines, keeping paragraphs intact

Every strategy returns a list of Chunk objects. A Chunk carries the text plus
the name of the document it came from, so retrieval results can later be scored
against the source_doc field in the eval set.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source_doc: str
    chunk_id: int


def fixed_chunks(text, source_doc, size=500):
    chunks = []
    for i in range(0, len(text), size):
        piece = text[i:i + size].strip()
        if piece:
            chunks.append(Chunk(piece, source_doc, len(chunks)))
    return chunks


def overlap_chunks(text, source_doc, size=500, overlap=100):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    step = size - overlap
    for i in range(0, len(text), step):
        piece = text[i:i + size].strip()
        if piece:
            chunks.append(Chunk(piece, source_doc, len(chunks)))
    return chunks


def paragraph_chunks(text, source_doc):
    chunks = []
    for block in text.split("\n\n"):
        piece = block.strip()
        if piece:
            chunks.append(Chunk(piece, source_doc, len(chunks)))
    return chunks


def chunk_document(text, source_doc, strategy="overlap", size=500, overlap=100):
    """Dispatch to the requested strategy."""
    if strategy == "fixed":
        return fixed_chunks(text, source_doc, size)
    if strategy == "overlap":
        return overlap_chunks(text, source_doc, size, overlap)
    if strategy == "paragraph":
        return paragraph_chunks(text, source_doc)
    raise ValueError(f"unknown strategy: {strategy}")
