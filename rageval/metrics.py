"""The four evaluation metrics.

Two are retrieval metrics scored against ground truth in the eval set, and two
are generation metrics scored on the produced answer. All return a value in
[0, 1] so they can be averaged across the eval set and compared between configs.

Retrieval metrics use the source_doc label as ground truth: a retrieved chunk
counts as relevant when it comes from the same document as the answer. This is
a coarse proxy, chosen deliberately so the metrics need no LLM and run offline.
The tradeoff is worth understanding and is a good thing to note in the README.

Generation metrics use token overlap as a stand-in for a semantic judge. With an
LLM judge you would replace the bodies of faithfulness() and answer_relevance()
with a graded prompt; the interface would not change.
"""

import re


def _tokens(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def context_precision(retrieved_chunks, gold_doc):
    """Fraction of retrieved chunks that come from the correct document."""
    if not retrieved_chunks:
        return 0.0
    hits = sum(1 for c in retrieved_chunks if c.source_doc == gold_doc)
    return hits / len(retrieved_chunks)


def context_recall(retrieved_chunks, gold_doc):
    """Whether the correct document was retrieved at all (1.0) or not (0.0).

    With one gold document per question, recall is binary: either at least one
    chunk from the right document was returned, or none was.
    """
    return 1.0 if any(c.source_doc == gold_doc for c in retrieved_chunks) else 0.0


def faithfulness(answer, retrieved_chunks):
    """Share of answer terms that are grounded in the retrieved context.

    An answer that introduces many terms absent from the context scores lower,
    which is the signal that it drifted away from its grounding.
    """
    answer_terms = _tokens(answer)
    if not answer_terms:
        return 0.0
    context_terms = set()
    for c in retrieved_chunks:
        context_terms |= _tokens(c.text)
    grounded = len(answer_terms & context_terms)
    return grounded / len(answer_terms)


def answer_relevance(answer, ground_truth):
    """Token-overlap F1 between the answer and the ground-truth answer."""
    a = _tokens(answer)
    g = _tokens(ground_truth)
    if not a or not g:
        return 0.0
    overlap = len(a & g)
    if overlap == 0:
        return 0.0
    precision = overlap / len(a)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)
