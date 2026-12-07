"""Parsing, section splitting, chunk metadata and latest-version marking."""

from pathlib import Path

import pytest

from app.ingest.chunker import build_chunks, latest_by_doc_id
from app.ingest.parser import load_documents, load_source_document
from tests.conftest import FIXTURE_DOCS


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_file_without_front_matter_is_rejected(tmp_path):
    # The answer key has no front matter, so it can never be indexed by accident.
    path = _write(tmp_path, "answers.md", "## Answers\n1. 24 days\n")
    with pytest.raises(ValueError, match="missing front matter"):
        load_source_document(path)


def test_unknown_team_is_rejected(tmp_path):
    path = _write(
        tmp_path,
        "bad.md",
        "---\ntitle: X\ndoc_id: x\nteam: legal\ndate: 2026-01-01\nversion: v1\n---\n\n## A\ntext\n",
    )
    with pytest.raises(ValueError, match="team must be one of"):
        load_source_document(path)


def test_empty_docs_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_subsection_mode_splits_on_h3_and_keeps_numbers():
    docs = load_documents(FIXTURE_DOCS)
    handbook = next(d for d in docs if d.doc_id == "employee-handbook")
    chunks = build_chunks(handbook, "subsection", is_latest=True)
    ids = [c.section_id for c in chunks]
    assert "5.3" in ids and "5.4" in ids and "3" in ids
    five_three = next(c for c in chunks if c.section_id == "5.3")
    assert five_three.citation == (
        "Employee Handbook > 5. Remote and Hybrid Working > 5.3 Working From Another Country"
    )
    assert "20 working days" in five_three.text


def test_chapter_mode_keeps_subsections_inside_the_chapter():
    docs = load_documents(FIXTURE_DOCS)
    handbook = next(d for d in docs if d.doc_id == "employee-handbook")
    chunks = build_chunks(handbook, "chapter", is_latest=True)
    chapter_five = next(c for c in chunks if c.section_id == "5")
    assert "20 working days" in chapter_five.text
    assert "500 USD" in chapter_five.text


def test_headings_inside_code_fences_are_not_sections(tmp_path):
    path = _write(
        tmp_path,
        "code.md",
        "---\ntitle: Code\ndoc_id: code\nteam: all\ndate: 2026-01-01\nversion: v1\n---\n\n"
        "## Real\n```md\n## Not a section\n```\nMore text.\n",
    )
    doc = load_source_document(path)
    chunks = build_chunks(doc, "chapter", is_latest=True)
    assert [c.section_title for c in chunks] == ["Real"]
    assert "## Not a section" in chunks[0].text


def test_only_newest_version_is_latest():
    docs = load_documents(FIXTURE_DOCS)
    latest = latest_by_doc_id(docs)
    leave = [d for d in docs if d.doc_id == "leave-policy"]
    assert len(leave) == 2
    assert latest["leave-policy"].version == "v2"
    chunks = [c for d in leave for c in build_chunks(d, "subsection", latest["leave-policy"] is d)]
    v2 = [c for c in chunks if c.version == "v2"]
    v1 = [c for c in chunks if c.version == "v1"]
    assert v2 and all(c.is_latest for c in v2)
    assert v1 and not any(c.is_latest for c in v1)


def test_chunk_ids_are_unique_within_a_document():
    docs = load_documents(FIXTURE_DOCS)
    for doc in docs:
        chunks = build_chunks(doc, "subsection", is_latest=True)
        assert len({c.section_id for c in chunks}) == len(chunks)
        assert len({c.chunk_id for c in chunks}) == len(chunks)
