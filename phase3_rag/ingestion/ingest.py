"""Phase 3 Lesson 3.1: deterministic, source-traceable ingestion and chunking.

Inputs: approved local TXT or HTML files (not live web crawling).
Outputs: JSONL chunks + a manifest describing version and chunk settings.
This is a teaching prototype, not a general-purpose production crawler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


# Resolve outputs relative to this script instead of the current shell folder.
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "processed"


def sha256_text(text: str) -> str:
    """Return a stable content fingerprint for a UTF-8 text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace without deleting meaningful punctuation/numbers."""
    # Convert Windows and old Mac line endings to Unix-style newlines.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated spaces/tabs, but preserve line breaks and headings.
    text = re.sub(r"[ \t]+", " ", text)
    # Limit blank lines to one, keeping section boundaries recognizable.
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


def load_source(path: Path) -> str:
    """Load an approved local TXT/HTML document, excluding common HTML clutter."""
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    # Read source data as Unicode; avoid losing non-English characters.
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".txt":
        return clean_text(raw)
    if path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Only .txt, .html and .htm files are supported in Lesson 3.1")

    # HTML extraction requires only Beautiful Soup, not a browser or GPU.
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    for unwanted in soup.select("script, style, nav, footer, header, noscript"):
        unwanted.decompose()
    # Prefer article/main content instead of the entire surrounding webpage.
    main = soup.select_one("main") or soup.select_one("article") or soup.body or soup
    lines = []
    for tag in main.find_all(["h1", "h2", "h3", "p"], recursive=True):
        value = tag.get_text(" ", strip=True)
        if not value:
            continue
        # A blank line makes each heading a new section in the toy parser.
        if tag.name.startswith("h") and lines:
            lines.append("")
        lines.append(value)
    return clean_text("\n".join(lines))


def split_sections(text: str) -> list[dict[str, str]]:
    """Parse simple heading + body blocks separated by a blank line.

    This intentionally matches the Phase 2 sample, not arbitrary web layouts.
    """
    sections = []
    for index, block in enumerate(re.split(r"\n\s*\n", clean_text(text))):
        if not block.strip():
            continue
        lines = block.split("\n", 1)
        heading = lines[0].strip() if len(lines) == 2 else f"Section {index + 1}"
        body = lines[1].strip() if len(lines) == 2 else lines[0].strip()
        if body:
            sections.append({"heading": heading, "text": body})
    return sections


def chunk_words(text: str, max_words: int = 10, overlap_words: int = 3) -> list[dict]:
    """Split on word boundaries, optionally repeating words across chunks."""
    if max_words < 1 or not (0 <= overlap_words < max_words):
        raise ValueError("Require max_words >= 1 and 0 <= overlap_words < max_words")
    words = text.split()
    output = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        output.append({
            "start_word": start,
            "end_word": end,
            "text": " ".join(words[start:end]),
            "word_count": end - start,
        })
        if end == len(words):
            break
        # Revisit the last N words to retain cross-chunk context.
        start = end - overlap_words
    return output


def ingest_document(path: Path, source_uri: str, max_words: int = 10,
                    overlap_words: int = 3) -> tuple[list[dict], dict]:
    """Convert one approved local document into versioned retrieval chunks."""
    if not source_uri.strip():
        raise ValueError("Provide a source URI for provenance")
    if max_words < 1 or not (0 <= overlap_words < max_words):
        raise ValueError("Invalid chunk size or overlap")
    source_text = load_source(path)
    if not source_text:
        raise ValueError("Source text is empty after extraction")

    document_id = sha256_text(source_uri)[:12]
    document_hash = sha256_text(source_text)
    sections = split_sections(source_text)
    chunks = []
    for section_index, section in enumerate(sections):
        for window in chunk_words(section["text"], max_words, overlap_words):
            # Fingerprint includes the source version: changed evidence gets new IDs.
            identity = (
                f"{document_id}|{document_hash}|{max_words}|{overlap_words}|"
                f"{section_index}|{section['heading']}|"
                f"{window['start_word']}|{window['text']}"
            )
            chunks.append({
                "chunk_id": sha256_text(identity)[:16],
                "document_id": document_id,
                "document_sha256": document_hash,
                "source_uri": source_uri,
                "section": section["heading"],
                "section_index": section_index,
                **window,
            })
    validate_chunks(chunks, max_words)
    manifest = {
        "source_uri": source_uri,
        "document_id": document_id,
        "document_sha256": document_hash,
        "section_count": len(sections),
        "chunk_count": len(chunks),
        "chunking_method": "word_window_v1",
        "max_words": max_words,
        "overlap_words": overlap_words,
    }
    return chunks, manifest


def validate_chunks(chunks: list[dict], max_words: int) -> None:
    """Stop if the ingestion output violates basic quality constraints."""
    if not chunks:
        raise ValueError("No usable chunks were created")
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected")
    for chunk in chunks:
        if not chunk["text"].strip() or not chunk["source_uri"]:
            raise ValueError("Chunk missing text or source provenance")
        if chunk["word_count"] != len(chunk["text"].split()):
            raise ValueError("Incorrect chunk word count")
        if chunk["word_count"] > max_words:
            raise ValueError("Chunk exceeds max_words")


def save_outputs(chunks: list[dict], manifest: dict, output_dir: Path) -> None:
    """Save machine-readable artifacts to deterministic local filenames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Command-line entry point, suitable for Colab or GitHub CI."""
    parser = argparse.ArgumentParser(description="Lesson 3.1 document ingestion")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-words", type=int, default=10)
    parser.add_argument("--overlap-words", type=int, default=3)
    args = parser.parse_args()

    chunks, manifest = ingest_document(
        path=args.input,
        source_uri=args.source_uri,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )
    save_outputs(chunks, manifest, args.out)
    print(f"Documents: 1 | Sections: {manifest['section_count']} | Chunks: {manifest['chunk_count']}")
    for chunk in chunks:
        print(f"{chunk['section']}: [{chunk['start_word']}:{chunk['end_word']}] {chunk['text']}")
    print(f"Saved: {args.out / 'chunks.jsonl'}")
    print(f"Saved: {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
