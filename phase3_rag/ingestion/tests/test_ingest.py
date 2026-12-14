"""Lesson 3.1 quality checks: run with python -m pytest -q."""

from pathlib import Path
import sys

import pytest

# Make ingest.py importable whether pytest runs from the repo root or this folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest import (chunk_words, clean_text, ingest_document, load_source, sha256_text, split_sections)


def test_cleaning_preserves_numbers_and_line_structure():
    # A fact such as '80 clinicians' must survive normalization.
    assert clean_text("  80   clinicians\r\n\r\n\r\nNext  ") == "80 clinicians\n\nNext"


def test_html_excludes_nav_and_footer(tmp_path):
    # Our HTML extractor should retain content from <main> only.
    file = tmp_path / "sample.html"
    file.write_text("<html><body><nav>Menu</nav><main><h2>Features</h2><p>Drug-interaction checks.</p></main><footer>Footer</footer></body></html>", encoding="utf-8")
    text = load_source(file)
    assert "Features\nDrug-interaction checks." == text
    assert "Menu" not in text and "Footer" not in text


def test_word_windows_overlap_without_losing_words():
    # 12 words become two overlapping windows of 10 and 5 words.
    windows = chunk_words("one two three four five six seven eight nine ten eleven twelve", 10, 3)
    assert [(w["start_word"], w["end_word"]) for w in windows] == [(0, 10), (7, 12)]
    assert windows[0]["text"].split()[-3:] == windows[1]["text"].split()[:3]


def test_invalid_chunk_settings_fail():
    # Overlap must be strictly less than the window length.
    with pytest.raises(ValueError):
        chunk_words("hello world", max_words=3, overlap_words=3)


def test_sample_creates_four_chunks_and_stable_ids(tmp_path):
    # The original Phase 2 fixture has two sections of twelve words each.
    src = tmp_path / "source.txt"
    src.write_text("Decision Support\nFor complex cases: differential generation with citations, drug-interaction checks, and case-comparison retrieval.\n\nDisease Monitor\nPopulation-level signal detection for outbreak response and resource allocation by public-health authorities.\n", encoding="utf-8")
    first, manifest = ingest_document(src, "repo://venera-ai/sample_context.txt")
    second, _ = ingest_document(src, "repo://venera-ai/sample_context.txt")
    assert manifest["section_count"] == 2
    assert manifest["chunk_count"] == 4
    assert [c["chunk_id"] for c in first] == [c["chunk_id"] for c in second]


def test_content_version_changes_when_source_changes(tmp_path):
    # Different evidence must not silently reuse old source-version IDs.
    src = tmp_path / "source.txt"
    src.write_text("Topic\nFirst statement.", encoding="utf-8")
    before, _ = ingest_document(src, "repo://example")
    src.write_text("Topic\nFirst statement updated.", encoding="utf-8")
    after, _ = ingest_document(src, "repo://example")
    assert before[0]["document_sha256"] != after[0]["document_sha256"]
    assert before[0]["chunk_id"] != after[0]["chunk_id"]


def test_chunk_config_changes_chunk_identifiers(tmp_path):
    # Changing the chunking parameters creates a different index version.
    src = tmp_path / "source.txt"
    src.write_text("Topic\nOne two three four five six seven eight nine ten eleven twelve.", encoding="utf-8")
    first, _ = ingest_document(src, "repo://source", max_words=10, overlap_words=3)
    second, _ = ingest_document(src, "repo://source", max_words=10, overlap_words=2)
    assert first[0]["chunk_id"] != second[0]["chunk_id"]


def test_repeated_headings_have_distinct_chunk_ids(tmp_path):
    # Separate sections may have the same heading and text without colliding.
    src = tmp_path / "repeated.txt"
    src.write_text("Overview\nSame explanation.\n\nOverview\nSame explanation.\n", encoding="utf-8")
    chunks, manifest = ingest_document(src, "repo://repeated")
    assert manifest["section_count"] == 2
    assert len(chunks) == 2
    assert len({chunk["chunk_id"] for chunk in chunks}) == 2
    assert [chunk["section_index"] for chunk in chunks] == [0, 1]


def test_default_output_path_is_based_on_script_folder():
    # Prevent the duplicated phase3_rag/ingestion path found in Colab.
    from ingest import DEFAULT_OUTPUT_DIR
    assert DEFAULT_OUTPUT_DIR == Path(__file__).resolve().parents[1] / "data" / "processed"


def test_cli_creates_valid_jsonl_and_manifest(tmp_path):
    # Run the actual command-line ingestion with disposable output files.
    import subprocess
    import sys
    import json

    src = tmp_path / "source.txt"
    src.write_text("Topic\nOne two three four five six seven eight nine ten eleven twelve.\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "ingest.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(src),
         "--source-uri", "repo://test", "--out", str(out_dir),
         "--max-words", "10", "--overlap-words", "3"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert "Chunks: 2" in result.stdout
    chunks = [json.loads(line) for line in (out_dir / "chunks.jsonl").read_text().splitlines()]
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert len(chunks) == manifest["chunk_count"] == 2
    assert all(chunk["source_uri"] == "repo://test" for chunk in chunks)
