"""Retrieval over the chunked corpus.

The default backend is TF-IDF from scikit-learn. It needs no model download and
no network, so the harness runs out of the box. TF-IDF is also a fair baseline:
if a fancier embedding backend cannot beat it, that is worth knowing.

An optional dense-embedding backend is included but disabled unless you install
sentence-transformers. The point of the harness is to compare configurations,
and swapping the backend is one such comparison.

Reranking is a simple lexical-overlap reranker by default. It reorders the
first-pass candidates so the ones sharing more query terms rise to the top.
A production system would use a cross-encoder here; the interface is the same,
so you can drop one in without touching the rest of the pipeline.
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _tokens(text):
    return set(re.findall(r"[a-z]+", text.lower()))


class TfidfRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query, top_k=3, rerank=False, first_pass=10):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]

        # rank all chunks by similarity, best first
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        if not rerank:
            picked = ranked[:top_k]
            return [self.chunks[i] for i in picked]

        # rerank: take a wider first pass, then reorder by query-term overlap
        candidates = ranked[:first_pass]
        q_terms = _tokens(query)
        reranked = sorted(
            candidates,
            key=lambda i: len(q_terms & _tokens(self.chunks[i].text)),
            reverse=True,
        )
        return [self.chunks[i] for i in reranked[:top_k]]


class DenseRetriever:
    """Optional dense backend. Requires: pip install sentence-transformers."""

    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode([c.text for c in chunks])

    def retrieve(self, query, top_k=3, rerank=False, first_pass=10):
        query_emb = self.model.encode([query])
        scores = cosine_similarity(query_emb, self.embeddings)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:top_k]]


def build_retriever(chunks, backend="tfidf"):
    if backend == "tfidf":
        return TfidfRetriever(chunks)
    if backend == "dense":
        return DenseRetriever(chunks)
    raise ValueError(f"unknown backend: {backend}")
