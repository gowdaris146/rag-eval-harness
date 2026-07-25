"""Run every config across the whole eval set and aggregate the scores.

For each config and each eval question, the pipeline produces an answer and the
chunks it retrieved. The four metrics are computed per question, then averaged
across the eval set to give one row of numbers per config. Those rows are what
you compare to decide which configuration is best, and to see the tradeoffs
between them.
"""

import json
from .pipeline import Pipeline
from . import metrics


def evaluate_config(config, corpus_dir, eval_set):
    pipeline = Pipeline(config, corpus_dir)
    totals = {
        "context_precision": 0.0,
        "context_recall": 0.0,
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
    }
    for item in eval_set:
        answer, retrieved = pipeline.answer(item["question"])
        gold = item["source_doc"]
        totals["context_precision"] += metrics.context_precision(retrieved, gold)
        totals["context_recall"] += metrics.context_recall(retrieved, gold)
        totals["faithfulness"] += metrics.faithfulness(answer, retrieved)
        totals["answer_relevance"] += metrics.answer_relevance(
            answer, item["ground_truth"]
        )
    n = len(eval_set)
    return {k: round(v / n, 3) for k, v in totals.items()}


def run_experiment(configs, corpus_dir, eval_set_path):
    with open(eval_set_path, encoding="utf-8") as f:
        eval_set = json.load(f)
    results = []
    for config in configs:
        scores = evaluate_config(config, corpus_dir, eval_set)
        results.append({"config": config.name, **scores})
    return results
