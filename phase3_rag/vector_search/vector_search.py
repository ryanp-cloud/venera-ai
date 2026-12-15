"""Lesson 3.2: offline semantic indexing and top-k vector retrieval.

This module uses the source-traceable JSONL chunks from Lesson 3.1.
It keeps model loading separate from the retrieval math so offline unit tests
can run without downloading model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# Resolve output paths from this file, not from Colab's working directory.
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_DIR = MODULE_DIR / "data" / "index"

# Use an accessible baseline embedding model with 384 output dimensions.
DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# Required information for linking retrieved evidence back to its source.
REQUIRED_FIELDS = (
    "chunk_id", "document_id", "document_sha256",
    "source_uri", "section", "text",
)


def sha256_file(path: Path) -> str:
    """Create a content fingerprint of the original chunk JSONL file."""
    # Read bytes so any change to the input file changes this fingerprint.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_chunks(path: Path) -> list[dict[str, Any]]:
    """Validate and return Lesson 3.1 JSONL records in their file order."""
    # Prevent silently indexing a missing file or the wrong Drive directory.
    if not path.is_file():
        raise FileNotFoundError(f"Chunk JSONL file not found: {path}")

    # Store validated records and track IDs to prevent ambiguous indexing.
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Read each JSONL record as a separate line, preserving the row order.
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        # Skip blank lines without shifting any meaningful chunk data.
        if not line.strip():
            continue

        # Report which line is invalid if JSON decoding fails.
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}") from exc

        # Only dictionaries with the expected provenance fields are accepted.
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object on line {line_number}")

        # Check for missing, nonstring, or empty required metadata.
        for field in REQUIRED_FIELDS:
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"Missing or empty {field} on line {line_number}")

        # Reject duplicate chunk IDs, which would break search provenance.
        if record["chunk_id"] in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {record['chunk_id']}")

        # Remember this ID and preserve the original source record.
        seen_ids.add(record["chunk_id"])
        records.append(record)

    # Do not create an empty vector index.
    if not records:
        raise ValueError("No usable chunks found in input JSONL")

    return records


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return finite float32 vectors with a norm of one per row."""
    # Convert numerical arrays into consistent float32 storage.
    matrix = np.asarray(vectors, dtype=np.float32)

    # Require a matrix of N rows and D positive embedding dimensions.
    if matrix.ndim != 2 or not all(size > 0 for size in matrix.shape):
        raise ValueError("Embeddings must have shape (num_chunks, dimension)")

    # Reject NaN and infinite values to prevent broken similarity results.
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be finite")

    # Compute the Euclidean length of every embedding row.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    # Reject zero vectors because cosine similarity would be undefined.
    if np.any(norms <= 0):
        raise ValueError("Cannot normalize zero-length embeddings")

    # Normalize all rows to unit length for cosine-equivalent dot products.
    return matrix / norms


def build_index(
    records: list[dict[str, Any]],
    embedding_model: Any,
    model_id: str,
    source_sha256: str,
    model_revision: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed chunks while maintaining exact row-to-metadata alignment."""
    # Reject empty corpora and missing model identifiers.
    if not records or not model_id.strip() or not source_sha256.strip():
        raise ValueError("Records, model ID and input fingerprint are required")

    # Include each section heading so the model sees the topic of each chunk.
    texts = [f"{record['section']}\n{record['text']}" for record in records]

    # Ask Sentence Transformers to embed document passages (not questions).
    raw_vectors = embedding_model.encode_document(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Validate shape, values and normalization independently of the model.
    vectors = normalize_vectors(raw_vectors)

    # Fail if the embedding model returned a different number of rows.
    if vectors.shape[0] != len(records):
        raise ValueError("Embedding row count does not match chunk count")

    # Store a metadata copy aligned position-for-position with the vectors.
    metadata = {
        "schema_version": 1,
        "embedding_model": model_id,
        "model_revision": model_revision,
        "input_chunks_sha256": source_sha256,
        "count": len(records),
        "dimension": int(vectors.shape[1]),
        "records": [
            {
                "chunk_id": record["chunk_id"],
                "document_id": record["document_id"],
                "document_sha256": record["document_sha256"],
                "source_uri": record["source_uri"],
                "section": record["section"],
                "text": record["text"],
            }
            for record in records
        ],
    }

    return vectors, metadata


def save_index(vectors: np.ndarray, metadata: dict[str, Any], out_dir: Path) -> None:
    """Write safe NumPy and JSON files without pickle serialization."""
    # Ensure the configured directory exists before writing artifacts.
    out_dir.mkdir(parents=True, exist_ok=True)

    # Store vectors in a NumPy array file rather than a pickle object.
    np.save(out_dir / "embeddings.npy", vectors, allow_pickle=False)

    # Keep model identity and source provenance readable as JSON.
    (out_dir / "index.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_index(index_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an index and reject mismatched, corrupt or unsafe artifacts."""
    # Parse metadata before trusting its row alignment with NumPy data.
    metadata = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))

    # Never allow Python objects to be deserialized from .npy files.
    vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)

    # Validate dtype and values, then normalize for reliable dot products.
    vectors = normalize_vectors(vectors)

    # Detect a stale index or accidentally swapped metadata file.
    records = metadata.get("records")
    if not isinstance(records, list) or len(records) != vectors.shape[0]:
        raise ValueError("Index metadata does not match embedding rows")

    # Check the stated dimension and count against the actual NumPy array.
    if metadata.get("dimension") != vectors.shape[1] or metadata.get("count") != len(records):
        raise ValueError("Index shape does not match its manifest")

    # Ensure row identity is unambiguous after disk loading.
    ids = [record.get("chunk_id") for record in records]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Index contains missing or duplicate chunk IDs")

    # Make sure we know which model must encode future queries.
    if not isinstance(metadata.get("embedding_model"), str) or not metadata["embedding_model"]:
        raise ValueError("Missing index model ID")

    return vectors, metadata



def assert_index_matches_chunks(metadata: dict[str, Any], chunks_path: Path) -> None:
    """Reject a vector index built from an older JSONL source file."""
    # Recompute the exact input file fingerprint before reusing old vectors.
    current_sha256 = sha256_file(chunks_path)

    # Refuse to use vectors if the user has since re-ingested the source.
    if current_sha256 != metadata.get("input_chunks_sha256"):
        raise ValueError("Index is stale: chunks.jsonl changed. Rebuild the vector index")


def search_index(
    question: str,
    embedding_model: Any,
    vectors: np.ndarray,
    metadata: dict[str, Any],
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Rank chunk vectors by cosine similarity with a query embedding."""
    # Reject empty questions or nonsensical requested result counts.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty query is required")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    # Use the query-specific interface of the same model as the index.
    raw_query = embedding_model.encode_query(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Convert a single query embedding into one row of float32 values.
    query = np.asarray(raw_query, dtype=np.float32).reshape(1, -1)
    query = normalize_vectors(query)[0]

    # A query embedding must have exactly the same dimensions as the index.
    if query.shape[0] != vectors.shape[1]:
        raise ValueError("Query dimension does not match index dimension")

    # Compute cosine scores using the dot product of normalized vectors.
    scores = vectors @ query

    # Stable sorting ensures deterministic ranking when scores are identical.
    ranked_positions = np.argsort(-scores, kind="stable")[:top_k]

    # Return original provenance rather than isolated untraceable text.
    results = []
    for rank, index in enumerate(ranked_positions, start=1):
        record = metadata["records"][int(index)]
        results.append({
            "rank": rank,
            "score": float(scores[index]),
            **record,
        })

    return results


def load_embedding_model(model_id: str, revision: str | None = None) -> Any:
    """Lazily download/load the real CPU model only during CLI execution."""
    # Keeping this import lazy means unit tests never download model weights.
    from sentence_transformers import SentenceTransformer

    # Keep the encoder on CPU; four tiny chunks do not require a GPU.
    return SentenceTransformer(model_id, revision=revision, device="cpu")


def main() -> None:
    """Command-line interface for indexing and searching Colab's JSONL data."""
    # Create the CLI and two explicit commands for the distinct workflow stages.
    parser = argparse.ArgumentParser(description="Venera Phase 3 semantic retrieval")
    commands = parser.add_subparsers(dest="command", required=True)

    # Index-building arguments specify source data and where to save results.
    build_parser = commands.add_parser("build", help="Embed and index a JSONL file")
    build_parser.add_argument("--chunks", required=True, type=Path)
    build_parser.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    build_parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    build_parser.add_argument("--revision", default=None)

    # Searching arguments load an existing index and rank a user question.
    query_parser = commands.add_parser("search", help="Search an existing vector index")
    query_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    query_parser.add_argument("--question", required=True)
    query_parser.add_argument("--top-k", type=int, default=2)
    query_parser.add_argument("--chunks", type=Path, default=None)

    # Parse arguments and dispatch to the appropriate stage.
    args = parser.parse_args()

    if args.command == "build":
        # Read validated chunks and fingerprint the source JSONL.
        records = load_chunks(args.chunks)
        source_hash = sha256_file(args.chunks)

        # Load a single embedding model for all documents.
        model = load_embedding_model(args.model, args.revision)

        # Build the in-memory index and write two local artifacts.
        vectors, metadata = build_index(
            records, model, args.model, source_hash, args.revision
        )
        save_index(vectors, metadata, args.out)

        # Print the embedding matrix shape and actual saved location.
        print(f"Indexed {len(records)} chunks, dimension {vectors.shape[1]}")
        print(f"Saved index to: {args.out.resolve()}")

    else:
        # Load both the vectors and the model ID saved during indexing.
        vectors, metadata = load_index(args.index)

        # Optionally reject old indexes if the original chunks have changed.
        if args.chunks is not None:
            assert_index_matches_chunks(metadata, args.chunks)

        # Reuse the same model ID and revision to encode query text.
        model = load_embedding_model(metadata["embedding_model"], metadata.get("model_revision"))

        # Retrieve passages ranked by similarity score.
        results = search_index(args.question, model, vectors, metadata, args.top_k)

        # Display scores and the source metadata for each passage.
        for result in results:
            print(f"#{result['rank']} | score={result['score']:.4f} | section={result['section']}")
            print(f"chunk_id={result['chunk_id']} | source={result['source_uri']}")
            print(result["text"])
            print()


if __name__ == "__main__":
    main()
