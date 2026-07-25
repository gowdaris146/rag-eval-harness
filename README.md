# RAG Evaluation Harness

A small framework for measuring whether a retrieval-augmented generation system
actually works, instead of just building one that returns answers. It ingests a
corpus, builds several RAG configurations that each differ in one setting, and
scores them side by side on four metrics so the tradeoffs between configurations
are visible.

The idea is that a RAG pipeline is easy to assemble and hard to judge. This
project focuses on the judging.

## What it measures

Two retrieval metrics and two generation metrics, each in the range 0 to 1:

- **Context precision** — of the chunks that were retrieved, what fraction came
  from the correct source document. Low precision means the model has to answer
  around noise.
- **Context recall** — whether the correct source document was retrieved at all.
  With one gold document per question this is binary per question and averaged
  across the set.
- **Faithfulness** — how much of the answer is grounded in the retrieved chunks,
  measured as the share of answer terms that appear in the context.
- **Answer relevance** — token-overlap F1 between the generated answer and the
  ground-truth answer in the eval set.

## How it works

```
corpus/*.txt
     |
   chunking            fixed | overlap | paragraph
     |
  retriever            TF-IDF (default) or dense embeddings
     |
  top-k chunks  --->  optional rerank
     |
  generate answer      local extractive (default) or OpenAI API
     |
   metrics             precision, recall, faithfulness, relevance
     |
  experiment           average each metric per config, compare
```

Each module does one job:

- `rageval/chunking.py` — splits documents into chunks by one of three
  strategies. Chunks carry their source document so retrieval can be scored.
- `rageval/retriever.py` — TF-IDF retrieval by default, with an optional dense
  backend and an optional lexical reranker.
- `rageval/llm.py` — generates the answer. Uses the OpenAI API if a key is set,
  otherwise a local extractive answerer so the harness runs with no network.
- `rageval/metrics.py` — the four metrics.
- `rageval/pipeline.py` — builds one runnable RAG system from one `Config`.
- `rageval/experiment.py` — runs every config across the eval set and averages.
- `run.py` — defines the configs to compare and prints the results table.

## The eval set

`data/eval_set.json` holds 30 question / ground-truth pairs, each tagged with
the source document that contains the answer. The corpus in `corpus/` is five
short explainer documents on RAG, embeddings, evaluation, chunking, and
fine-tuning. Every eval answer is grounded in one of those documents, so
retrieval can be scored against the `source_doc` label without needing a human
judge at run time.

## Running it

```bash
pip install -r requirements.txt
python run.py
```

That runs entirely offline and prints one row of metrics per configuration,
then saves them to `results/results.json`.

### Optional upgrades

- **Better answers:** set an OpenAI key to switch generation from the local
  extractive answerer to a real model.
  ```bash
  export OPENAI_API_KEY=sk-...
  python run.py
  ```
- **Dense retrieval:** `pip install sentence-transformers`, then use
  `backend="dense"` in a `Config` to compare embeddings against the TF-IDF
  baseline.

## Reading the results

The configurations in `run.py` each change one variable against the baseline:
chunk size, top-k, chunking strategy, and reranking. Comparing the rows shows
how each choice moves the metrics. The clearest pattern is the precision-recall
tradeoff as top-k changes: retrieving fewer chunks raises precision and can hurt
recall, while retrieving more chunks does the reverse.

## Honest limitations

These are deliberate simplifications, kept visible rather than hidden:

- **Retrieval relevance uses document-level labels.** A chunk counts as relevant
  when it comes from the right document, which is coarser than judging each chunk
  on its own. It needs no LLM and runs offline, at the cost of precision.
- **Generation metrics use token overlap, not a semantic judge.** In local mode
  faithfulness is near the ceiling because the extractive answerer only ever uses
  sentences from the retrieved chunks, so almost every answer term is grounded by
  construction. Answer relevance stays modest for the same reason: extractive
  answers are rougher than generated ones. Swapping in an LLM judge or the API
  answerer is where these two metrics become discriminating. The metric
  interfaces do not change when you do.
- **The corpus is small.** Five documents keep the eval set easy to understand
  and fast to run. The framework does not assume that size; point it at a larger
  `corpus/` and a larger eval set and it behaves the same.

## Extending it

- Add configs to `run.py` to test other ideas.
- Point `corpus/` and `data/eval_set.json` at your own domain.
- Replace the lexical reranker in `retriever.py` with a cross-encoder.
- Replace the token-overlap generation metrics in `metrics.py` with an LLM judge.
