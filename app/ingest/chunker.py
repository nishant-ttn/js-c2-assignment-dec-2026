"""Split documents into sections and keep metadata for citations.

Two modes for the chunking experiment:
- "subsection": each ### subsection is its own chunk (intro text stays with its ## chapter).
- "chapter": each ## chapter is one chunk, including its ### subsections.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from app.config import CHUNK_MODES
from app.ingest.parser import SourceDocument

H2_PATTERN = re.compile(r"^##\s+(.+?)\s*$")
H3_PATTERN = re.compile(r"^###\s+(.+?)\s*$")
FENCE_PATTERN = re.compile(r"^\s*(```|~~~)")
NUMBER_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s|$)")
SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    is_latest: bool
    section_id: str
    section_title: str
    citation: str
    text: str
    embed_text: str = field(repr=False, default="")


@dataclass
class _Sub:
    title: str
    lines: list[str]


@dataclass
class _Section:
    title: str
    intro: list[str]
    subs: list[_Sub]


def _parse_sections(body: str) -> list[_Section]:
    sections: list[_Section] = []
    current = _Section(title="Introduction", intro=[], subs=[])
    sub: _Sub | None = None
    fence_marker: str | None = None

    for line in body.splitlines():
        fence = FENCE_PATTERN.match(line)
        if fence:
            marker = fence.group(1)
            if fence_marker is None:
                fence_marker = marker
            elif marker == fence_marker:
                fence_marker = None
            (sub.lines if sub is not None else current.intro).append(line)
            continue

        if fence_marker is None:
            h2 = H2_PATTERN.match(line)
            if h2:
                if _has_content(current):
                    sections.append(current)
                current = _Section(title=h2.group(1), intro=[], subs=[])
                sub = None
                continue
            h3 = H3_PATTERN.match(line)
            if h3:
                sub = _Sub(title=h3.group(1), lines=[])
                current.subs.append(sub)
                continue

        (sub.lines if sub is not None else current.intro).append(line)

    if _has_content(current):
        sections.append(current)
    return sections


def _has_content(section: _Section) -> bool:
    """Keep real chapters even if empty; drop the preamble unless it has text."""
    if section.title != "Introduction" or section.subs:
        return True
    return any(line.strip() for line in section.intro)


def _section_id_for(title: str) -> str:
    match = NUMBER_PATTERN.match(title)
    if match:
        return match.group(1)
    slug = SLUG_PATTERN.sub("-", title.lower()).strip("-")
    return slug or "section"


def _join(lines: list[str]) -> str:
    return "\n".join(lines).strip()


def _emit_candidates(
    section: _Section, mode: str
) -> list[tuple[str, str | None, str]]:
    """Return (section_title, parent_title, text) tuples for one ## chapter."""
    if mode == "chapter":
        parts = list(section.intro)
        for sub in section.subs:
            parts.append(f"### {sub.title}")
            parts.extend(sub.lines)
        return [(section.title, None, _join(parts))]

    if not section.subs:
        return [(section.title, None, _join(section.intro))]

    out: list[tuple[str, str | None, str]] = []
    intro = _join(section.intro)
    if intro:
        out.append((section.title, None, f"## {section.title}\n{intro}"))
    for sub in section.subs:
        out.append((sub.title, section.title, f"### {sub.title}\n{_join(sub.lines)}"))
    return out


def _version_key(version: str) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", version)
    return tuple(int(n) for n in numbers) if numbers else (0,)


def latest_by_doc_id(documents: list[SourceDocument]) -> dict[str, SourceDocument]:
    """Pick the newest version of each doc_id (by date, then version number)."""
    latest: dict[str, SourceDocument] = {}
    for doc in documents:
        current = latest.get(doc.doc_id)
        if current is None or (doc.date, _version_key(doc.version)) > (
            current.date,
            _version_key(current.version),
        ):
            latest[doc.doc_id] = doc
    return latest


def build_chunks(doc: SourceDocument, mode: str, is_latest: bool) -> list[Chunk]:
    if mode not in CHUNK_MODES:
        raise ValueError(f"unknown chunk mode: {mode!r}")

    chunks: list[Chunk] = []
    used_ids: set[str] = set()
    for section_title, parent_title, text in (
        candidate
        for section in _parse_sections(doc.body)
        for candidate in _emit_candidates(section, mode)
    ):
        if not text.strip():
            continue

        section_id = _section_id_for(section_title)
        unique_id = section_id
        counter = 2
        while unique_id in used_ids:
            unique_id = f"{section_id}-{counter}"
            counter += 1
        used_ids.add(unique_id)

        path = " > ".join(part for part in (doc.title, parent_title, section_title) if part)
        chunk_key = f"{doc.doc_id}|{doc.version}|{unique_id}"
        chunks.append(
            Chunk(
                chunk_id=hashlib.sha256(chunk_key.encode("utf-8")).hexdigest()[:24],
                doc_id=doc.doc_id,
                title=doc.title,
                team=doc.team,
                date=doc.date,
                version=doc.version,
                is_latest=is_latest,
                section_id=unique_id,
                section_title=section_title,
                citation=path,
                text=text,
                embed_text=f"{path}\n{text}",
            )
        )
    return chunks
