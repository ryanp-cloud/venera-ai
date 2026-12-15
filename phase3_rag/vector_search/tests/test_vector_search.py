"""Offline tests for Lesson 3.2; no network access or ML weights needed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Import module directly from the sibling directory, including in Colab.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vector_search import (
    DEFAULT_INDEX_DIR,
    build_index,
    assert_index_matches_chunks,
    load_chunks,
    load_index,
    normalize_vectors,
    save_index,
    search_index,
    sha256_file,
)


# Two mock chunks with distinct sections provide an inspectable toy corpus.
@pytest.fixture
def records():
    return [
        {
            "chunk_id": "a1", "document_id": "doc1", "document_sha256": "hash1",
            "source_uri": "repo://demo", "section": "Decision Support",
            "text": "Drug-interaction checks and citations.",
        },
        {
            "chunk_id": "b2", "document_id": "doc1", "document_sha256": "hash1",
            "source_uri": "repo://demo", "section": "Disease Monitor",
            "text": "Population-level outbreak monitoring.",
        },
    ]


# Fake model returns known orthogonal vectors without downloading ML weights.
class FakeEmbeddingModel:
    def encode_document(self, texts, **kwargs):
        return np.array(
            [[2.0, 0.0, 0.0] if "Decision Support" in text else [0.0, 3.0, 0.0]
             for text in texts],
            dtype=np.float32,
        )

    def encode_query(self, text, **kwargs):
        return np.array([5.0, 0.0, 0.0] if "interaction" in text.lower()
                        else [0.0, 6.0, 0.0], dtype=np.float32)


def test_read_jsonl_with_provenance(tmp_path, records):
    # Read both records without modifying their order or metadata.
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    assert load_chunks(path) == records
    assert len(sha256_file(path)) == 64


def test_rejects_duplicate_chunk_ids(tmp_path, records):
    # Duplicate IDs would prevent reliable row-to-source mapping.
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(records[0]) for _ in range(2)), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_chunks(path)


def test_rejects_missing_source_metadata(tmp_path, records):
    # A chunk without source provenance must not enter retrieval.
    records[0]["source_uri"] = ""
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(records[0]), encoding="utf-8")
    with pytest.raises(ValueError, match="source_uri"):
        load_chunks(path)


def test_rejects_invalid_json(tmp_path):
    # Bad JSON should mention the problematic row number.
    path = tmp_path / "chunks.jsonl"
    path.write_text("{broken json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_chunks(path)


def test_normalization_handles_unit_length():
    # [3,4] and [0,5] should each become vectors with a norm of one.
    matrix = normalize_vectors(np.array([[3, 4], [0, 5]], dtype=np.float32))
    assert matrix.shape == (2, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_rejects_zero_and_nonfinite_vectors():
    # Zero vectors and NaNs cannot support valid cosine similarity.
    with pytest.raises(ValueError, match="zero-length"):
        normalize_vectors(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        normalize_vectors(np.array([[float("nan"), 1.0]]))


def test_build_index_preserves_row_alignment(records):
    # The first row must still map to the first document chunk after encoding.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    assert vectors.shape == (2, 3)
    assert [row["chunk_id"] for row in meta["records"]] == ["a1", "b2"]
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_known_query_returns_correct_top_chunk(records):
    # The fake interaction query must retrieve the Decision Support passage.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    results = search_index("Medication interaction checks?", FakeEmbeddingModel(), vectors, meta, top_k=2)
    assert results[0]["chunk_id"] == "a1"
    assert results[0]["section"] == "Decision Support"
    assert results[0]["score"] == pytest.approx(1.0)


def test_other_query_retrieves_disease_monitor(records):
    # The other mock question points to the orthogonal monitor vector.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    results = search_index("How do they monitor outbreaks?", FakeEmbeddingModel(), vectors, meta, top_k=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "b2"


def test_index_roundtrip_is_safe_and_lossless(tmp_path, records):
    # Saved .npy vectors and JSON metadata must reload with the same alignment.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    save_index(vectors, meta, tmp_path)
    restored_vectors, restored_meta = load_index(tmp_path)
    assert np.allclose(vectors, restored_vectors)
    assert restored_meta == meta


def test_rejects_metadata_shape_mismatch(tmp_path, records):
    # A stale JSON manifest is not allowed to pair with mismatched vectors.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    save_index(vectors, meta, tmp_path)
    meta["dimension"] = 999
    (tmp_path / "index.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="shape"):
        load_index(tmp_path)


def test_rejects_wrong_query_dimensions(records):
    # A model with incompatible embedding dimensions must fail loudly.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")

    class WrongDimModel:
        def encode_query(self, text, **kwargs):
            return np.array([1.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="dimension"):
        search_index("question", WrongDimModel(), vectors, meta)


def test_rejects_empty_queries_and_invalid_k(records):
    # Empty prompts and top-k <= 0 should not silently return hits.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    with pytest.raises(ValueError, match="nonempty"):
        search_index("  ", FakeEmbeddingModel(), vectors, meta)
    with pytest.raises(ValueError, match="top_k"):
        search_index("good query", FakeEmbeddingModel(), vectors, meta, top_k=0)


def test_k_greater_than_corpus_returns_only_available_chunks(records):
    # Top-k can be larger than the dataset without duplicating results.
    vectors, meta = build_index(records, FakeEmbeddingModel(), "fake-v1", "hash")
    results = search_index("interaction question", FakeEmbeddingModel(), vectors, meta, top_k=10)
    assert len(results) == len(records) == 2


def test_default_output_is_relative_to_module_not_current_directory():
    # Prevent the nested-path bug encountered in the previous Colab lesson.
    assert DEFAULT_INDEX_DIR == Path(__file__).resolve().parents[1] / "data" / "index"


def test_index_matches_unchanged_source(tmp_path, records):
    # The correct source fingerprint should match the saved manifest.
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    _, metadata = build_index(records, FakeEmbeddingModel(), "fake-v1", sha256_file(path))
    assert_index_matches_chunks(metadata, path)


def test_stale_index_rejected_when_chunks_file_changes(tmp_path, records):
    # New source content requires the index to be rebuilt.
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    _, metadata = build_index(records, FakeEmbeddingModel(), "fake-v1", sha256_file(path))
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        assert_index_matches_chunks(metadata, path)
