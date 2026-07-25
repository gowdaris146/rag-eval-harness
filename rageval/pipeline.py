"""A single RAG pipeline built from one configuration.

A Config names every choice the experiment varies: how documents are chunked,
which retrieval backend is used, how many chunks are returned, and whether
reranking is applied. Building a Pipeline from a Config gives one system whose
quality can be measured. Comparing Configs is the whole point of the harness.
"""

import os
from dataclasses import dataclass
from .chunking import chunk_document
from .retriever import build_retriever
from .llm import generate_answer


@dataclass
class Config:
    name: str
    chunk_strategy: str = "overlap"
    chunk_size: int = 500
    chunk_overlap: int = 100
    backend: str = "tfidf"
    top_k: int = 3
    rerank: bool = False


class Pipeline:
    def __init__(self, config, corpus_dir):
        self.config = config
        chunks = []
        for fname in sorted(os.listdir(corpus_dir)):
            if not fname.endswith(".txt"):
                continue
            with open(os.path.join(corpus_dir, fname), encoding="utf-8") as f:
                text = f.read()
            chunks.extend(
                chunk_document(
                    text,
                    source_doc=fname,
                    strategy=config.chunk_strategy,
                    size=config.chunk_size,
                    overlap=config.chunk_overlap,
                )
            )
        self.chunks = chunks
        self.retriever = build_retriever(chunks, backend=config.backend)

    def answer(self, question):
        retrieved = self.retriever.retrieve(
            question, top_k=self.config.top_k, rerank=self.config.rerank
        )
        answer = generate_answer(question, retrieved)
        return answer, retrieved
