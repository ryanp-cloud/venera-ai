# Venera AI — Phase 3 Lesson 3.2: Embeddings and Vector Search

An educational offline, in-memory semantic retrieval system built on Lesson 3.1's `chunks.jsonl`. It is **not** a vector database, website crawler, clinical search engine, or end-to-end RAG answer generator.

## Learning objectives

1. Use a sentence embedding model to map chunks into numerical vectors.
2. Normalize embeddings and rank by cosine similarity.
3. Save and reload a source-traceable index with row alignment.
4. Evaluate retrieval with positive/negative examples and avoid treating similarity scores as probabilities.

## Install

For real embeddings in Colab (CPU is sufficient for four chunks):

```bash
python -m pip install -r phase3_rag/vector_search/requirements.txt
```

For unit tests, only `numpy` and `pytest` are required. The model is downloaded on the first real build/query unless cached.

## Build and search (run from repo root)

```bash
python phase3_rag/vector_search/vector_search.py build \
  --chunks phase3_rag/ingestion/data/processed/chunks.jsonl

python phase3_rag/vector_search/vector_search.py search \
  --question 'Can Venera AI check medication interactions?' \
  --top-k 2 \
  --chunks phase3_rag/ingestion/data/processed/chunks.jsonl

python -m pytest -q phase3_rag/vector_search/tests
```

The build creates `data/index/embeddings.npy` and `data/index/index.json` inside the vector-search module. These artifacts are ignored by Git.

## Expected behavior

- 4 source chunks → matrix shape `(4, 384)` when using `sentence-transformers/all-MiniLM-L6-v2`.
- Query and document vectors are normalized to unit length.
- Search returns ranked chunks with section, chunk ID, score, and source URI.
- For interactions, expect Decision Support **among relevant top hits**; for outbreak monitoring, expect Disease Monitor **among relevant top hits**. Exact rankings and similarity scores depend on model version and chunk text; **do not hardcode or assume a particular score**.
- The 17 deterministic automated tests use a fake embedding model; they do **not** prove real-model retrieval quality. Evaluate with the real model on your sample corpus in Colab.

## Working from your existing Google Drive folder

Your current folder is typically:

`/content/drive/MyDrive/Venera_AI/1_code/venera_phase3_lesson3_1_starter`

Unzip the supplied starter at this project root (the zip already contains the `phase3_rag/vector_search/` path). The old generated `chunks.jsonl` may be in the **legacy duplicated** path:

`phase3_rag/ingestion/phase3_rag/ingestion/data/processed/chunks.jsonl`

Alternatively, use the corrected canonical path `phase3_rag/ingestion/data/processed/chunks.jsonl`, which is where the merged Lesson 3.1 script saves output when run without `--out`.

## Limitations and safety

- Semantic similarity selects nearest neighbors even for questions with **no answer in the corpus**. A higher score is **not** evidence of truth, and is not an answer confidence probability. In Phase 3.4, evaluate evidence sufficiency and abstention (including unresolved LIM-001: hospital adoption count).
- The model card documents 384-dimensional output. Longer documents can exceed the embedder's token limit; our short chunks are within scope.
- For stronger reproducibility, pin the exact Hugging Face model revision and library versions. The lesson's default index records the model ID but does not pin a fixed revision.
- Never commit derived text, vectors, private information, tokens, patient data or model weights. Check provenance and source permissions before ingestion.
- `embeddings.npy` and `index.json` are local toy index artifacts. A scalable vector store will come later if useful.

## GitHub milestone

Create branch `feature/phase3-embeddings-vector-search`, add only:

- `phase3_rag/vector_search/vector_search.py`
- `phase3_rag/vector_search/tests/test_vector_search.py`
- `phase3_rag/vector_search/requirements.txt`
- `phase3_rag/vector_search/README.md`
- `phase3_rag/vector_search/.gitignore`

Review test results and the diff, then create a PR targeting `main`. Do not merge before code review and CI.

Pass `--chunks` during search to detect whether the input JSONL has changed since index creation; if stale, rebuild before searching.
