"""Entry point: compare several RAG configurations on the eval set.

Run:
    python run.py

Each Config below changes one thing so the effect is isolated. Add your own
rows to test other ideas. Results print as a table and are saved to
results/results.json.
"""

import json
import os
from rageval import Config, run_experiment

CORPUS_DIR = "corpus"
EVAL_SET = "data/eval_set.json"

# Each config isolates one variable against the baseline.
CONFIGS = [
    Config(name="baseline_k3", chunk_strategy="overlap", top_k=3),
    Config(name="small_chunks_k3", chunk_strategy="overlap", chunk_size=250, top_k=3),
    Config(name="large_chunks_k3", chunk_strategy="overlap", chunk_size=800, top_k=3),
    Config(name="baseline_k1", chunk_strategy="overlap", top_k=1),
    Config(name="baseline_k5", chunk_strategy="overlap", top_k=5),
    Config(name="paragraph_k3", chunk_strategy="paragraph", top_k=3),
    Config(name="reranked_k3", chunk_strategy="overlap", top_k=3, rerank=True),
]


def print_table(results):
    cols = ["config", "context_precision", "context_recall",
            "faithfulness", "answer_relevance"]
    widths = {c: max(len(c), max(len(str(r[c])) for r in results)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in results:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def main():
    results = run_experiment(CONFIGS, CORPUS_DIR, EVAL_SET)
    print_table(results)
    os.makedirs("results", exist_ok=True)
    with open("results/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to results/results.json")


if __name__ == "__main__":
    main()
