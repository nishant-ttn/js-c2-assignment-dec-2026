"""Load source Markdown documents and validate their front matter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import frontmatter

REQUIRED_FIELDS = ("title", "doc_id", "team", "date", "version")
DOCUMENT_TEAMS = frozenset({"hr", "finance", "all"})


@dataclass(frozen=True)
class SourceDocument:
    title: str
    doc_id: str
    team: str
    date: str
    version: str
    source_file: str
    body: str


def load_source_document(path: Path) -> SourceDocument:
    post = frontmatter.load(path)
    missing = [field for field in REQUIRED_FIELDS if post.metadata.get(field) is None]
    if missing:
        # Files without front matter (for example the answer key) are rejected here.
        raise ValueError(f"{path.name}: missing front matter fields: {', '.join(missing)}")

    values = {field: str(post.metadata[field]).strip() for field in REQUIRED_FIELDS}
    if values["team"] not in DOCUMENT_TEAMS:
        raise ValueError(
            f"{path.name}: team must be one of {sorted(DOCUMENT_TEAMS)}, got {values['team']!r}"
        )
    if not values["title"] or not values["doc_id"]:
        raise ValueError(f"{path.name}: title and doc_id cannot be empty")

    return SourceDocument(
        title=values["title"],
        doc_id=values["doc_id"],
        team=values["team"],
        date=values["date"],
        version=values["version"],
        source_file=path.name,
        body=post.content,
    )


def load_documents(docs_dir: Path) -> list[SourceDocument]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Document directory does not exist: {docs_dir}")
    paths = sorted(docs_dir.rglob("*.md"))
    if not paths:
        raise FileNotFoundError(
            f"No Markdown documents found in {docs_dir}. Add the source documents first."
        )
    return [load_source_document(path) for path in paths]
