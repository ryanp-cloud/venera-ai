# Phase 3 — Lesson 3.1: Document ingestion and chunking

A learning exercise using the public example text already present in the Venera AI repo. This is an offline ingestion pipeline; it does **not** crawl or automatically copy websites.

## Setup

```bash
python -m pip install beautifulsoup4 pytest
python phase3_rag/ingestion/ingest.py \
  --input phase2_llm/website_assistant/sample_context.txt \
  --source-uri https://github.com/ryanp-cloud/venera-ai/blob/main/phase2_llm/website_assistant/sample_context.txt \
  --max-words 10 --overlap-words 3
python -m pytest -q phase3_rag/ingestion/tests
```

By default, outputs are written next to the script in `phase3_rag/ingestion/data/processed/` **regardless of the shell working directory**. Supply `--out /absolute/path` to override. Generated outputs are excluded from Git. The chunk IDs are stable for a particular source URI, content version and chunking configuration.

## Scope and limitations

- The text splitter assumes blank-line-delimited sections, with the first line serving as a heading. Arbitrary HTML layouts require a more sophisticated parser.
- Word windows are a teaching aid; next lesson uses actual tokenizer counts and embeddings.
- All source text is illustrative training context from the merged repository; no hospital adoption figures are established.
- No PHI, credentials, private medical documents or unauthorized website copies should be committed.
- Automated ingestion does not solve the model's known unsupported-answer/abstention limitation (LIM-001).

## Reproducibility and validation

Run from the repository root:

```bash
python -m pytest -q phase3_rag/ingestion/tests
python phase3_rag/ingestion/ingest.py \
  --input phase2_llm/website_assistant/sample_context.txt \
  --source-uri repo://venera-ai/sample_context.txt \
  --max-words 10 --overlap-words 3
```

Expected: **1 document, 2 sections, 4 chunks**.
Changing chunk size to 6 with overlap 2 creates 6 chunks;
size 50 with no overlap gives 2 chunks.
The `section_index` field distinguishes identical headings.
Stable hashes and IDs distinguish changed evidence versions.
This prototype does not automatically verify model answers.
