"""Paper records and the plain-Python helpers around them.

Nothing here calls a model. It is the deterministic part of the system:
deduplication keys, the reducer that merges papers found by parallel
search subagents, relevance ranking, citation checking and the bibliography.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

CITATION_RE = re.compile(r"\[(P\d+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_TAG_RE = re.compile(r"<[^>]{1,200}>")
_LEADING_LABEL_RE = re.compile(r"^(?:abstract|summary)\s*[:.]?\s+", re.I)


def clean_text(text: str | None) -> str | None:
    """Strip markup that some databases leave in abstracts and titles (JATS XML
    such as <jats:p>, HTML tags and entities) and a leading "Abstract" label."""
    if not text:
        return text
    text = " ".join(html.unescape(_TAG_RE.sub(" ", text)).split())
    return _LEADING_LABEL_RE.sub("", text) or None
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is",
    "it", "of", "on", "or", "that", "the", "their", "this", "to", "using", "via", "with",
}


class Paper(BaseModel):
    """One paper, normalised across all databases."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str | None = None
    venue: str | None = None
    citations: int = 0
    doi: str | None = None
    url: str | None = None
    source: str
    # Filled in later:
    ref: str | None = None          # short citation key, e.g. "P7" (assigned by the reducer)
    relevance: float = 0.0          # 0..1 score against the sub-question that found it
    found_by: list[str] = Field(default_factory=list)  # sub-questions that surfaced it
    excluded: bool = False          # set by a human or the lead via drop_papers

    @field_validator("title", "abstract", mode="before")
    @classmethod
    def _strip_markup(cls, value: Any) -> Any:
        return clean_text(value) if isinstance(value, str) else value


def normalize_title(title: str) -> str:
    return " ".join(_WORD_RE.findall(title.lower()))


def paper_key(paper: dict[str, Any] | Paper) -> str:
    """Stable dedupe key: DOI when present, else the normalised title."""
    p = paper.model_dump() if isinstance(paper, Paper) else paper
    doi = (p.get("doi") or "").lower().strip()
    doi = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if doi:
        return f"doi:{doi}"
    return f"title:{normalize_title(p.get('title') or '')}"


def merge_papers(
    existing: dict[str, dict[str, Any]] | None, new: dict[str, dict[str, Any]] | None
) -> dict[str, dict[str, Any]]:
    """LangGraph reducer for the shared paper store.

    Parallel `research` calls each return a batch of papers; LangGraph applies
    their updates one after another through this function. New papers get the
    next free `P<n>` key. Papers already in the store are merged field by
    field, so a later update can set `excluded=True` or add a `found_by` entry
    without losing data.
    """
    merged = dict(existing or {})
    for key, incoming in (new or {}).items():
        if key in merged:
            current = dict(merged[key])
            for field, value in incoming.items():
                if field == "ref":
                    continue  # refs never change once assigned
                if field == "found_by":
                    current["found_by"] = sorted(set(current.get("found_by", [])) | set(value or []))
                elif field in ("citations", "relevance"):
                    current[field] = max(current.get(field) or 0, value or 0)
                elif field == "excluded":
                    current[field] = bool(value)
                elif value not in (None, "", []) and not current.get(field):
                    current[field] = value
            merged[key] = current
        else:
            entry = dict(incoming)
            entry["ref"] = f"P{len(merged) + 1}"
            merged[key] = entry
    return merged


def dedupe(papers: list[Paper]) -> list[Paper]:
    """Collapse duplicates inside one search batch, keeping the richest record."""
    by_key: dict[str, Paper] = {}
    for paper in papers:
        if not paper.title.strip():
            continue
        key = paper_key(paper)
        if key not in by_key:
            by_key[key] = paper
            continue
        kept = by_key[key]
        kept.citations = max(kept.citations, paper.citations)
        for field in ("abstract", "venue", "doi", "url", "year"):
            if not getattr(kept, field) and getattr(paper, field):
                setattr(kept, field, getattr(paper, field))
    return list(by_key.values())


def _terms(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


def lexical_relevance(query: str, paper: Paper) -> float:
    """Share of query terms found in the title (weighted double) and abstract."""
    q = _terms(query)
    if not q:
        return 0.0
    title_hits = len(q & _terms(paper.title))
    abstract_hits = len(q & _terms(paper.abstract or ""))
    return min(1.0, (2 * title_hits + abstract_hits) / (2 * len(q)))


def rank(query: str, papers: list[Paper], keep: int, min_year: int | None = None) -> list[Paper]:
    """Score papers against the sub-question and keep the best `keep`.

    Score = 0.75 * relevance + 0.25 * log-scaled citations. Relevance uses
    sentence-transformers embeddings when the optional `embeddings` extra is
    installed, and keyword overlap otherwise.
    """
    candidates = [
        p for p in papers
        if p.title and (min_year is None or p.year is None or p.year >= min_year)
    ]
    if not candidates:
        return []

    scores = _embedding_relevance(query, candidates)
    if scores is None:
        scores = [lexical_relevance(query, p) for p in candidates]
    for paper, score in zip(candidates, scores):
        paper.relevance = round(float(score), 3)

    max_cites = max((p.citations for p in candidates), default=0)

    def combined(p: Paper) -> float:
        cite_score = math.log1p(p.citations) / math.log1p(max_cites) if max_cites else 0.0
        return 0.75 * p.relevance + 0.25 * cite_score

    return sorted(candidates, key=combined, reverse=True)[:keep]


_embedder: Any = None


def _embedding_relevance(query: str, papers: list[Paper]) -> list[float] | None:
    global _embedder
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [f"{p.title}. {(p.abstract or '')[:600]}" for p in papers]
    vectors = _embedder.encode([query, *texts], normalize_embeddings=True)
    q, docs = vectors[0], vectors[1:]
    return [max(0.0, float(d @ q)) for d in docs]


def active_papers(store: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Papers not excluded, in ref order."""
    papers = [p for p in store.values() if not p.get("excluded")]
    return sorted(papers, key=lambda p: int((p.get("ref") or "P0")[1:]))


_PAREN_REFS_RE = re.compile(r"\((\s*P\d+(?:\s*[,;]\s*P\d+)*\s*)\)")
_BARE_REF_RE = re.compile(r"(?<![\[\w])(P\d+)(?![\]\w])")


def normalize_citations(text: str, valid_refs: set[str]) -> str:
    """Rewrite citations of known papers as [P#], the only form the citation
    check and the UI understand. Models sometimes write (P3), (P3, P8) or a bare
    P3, especially when revising. Refs not in `valid_refs` are left alone, so
    the citation check still flags invented ones."""
    def paren(m: re.Match) -> str:
        refs = re.findall(r"P\d+", m.group(1))
        if all(r in valid_refs for r in refs):
            return "".join(f"[{r}]" for r in refs)
        return m.group(0)

    text = _PAREN_REFS_RE.sub(paren, text)
    return _BARE_REF_RE.sub(lambda m: f"[{m.group(1)}]" if m.group(1) in valid_refs else m.group(0), text)


def check_citations(text: str, store: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare the refs cited in a draft with the paper store (no model involved)."""
    cited = sorted(set(CITATION_RE.findall(text)), key=lambda r: int(r[1:]))
    by_ref = {p["ref"]: p for p in store.values() if p.get("ref")}
    unknown = [r for r in cited if r not in by_ref]
    excluded = [r for r in cited if r in by_ref and by_ref[r].get("excluded")]
    active_refs = [p["ref"] for p in active_papers(store)]
    grounded = [r for r in cited if r in by_ref and not by_ref[r].get("excluded")]
    return {
        "cited": cited,
        "unknown_refs": unknown,
        "excluded_refs_cited": excluded,
        "uncited_refs": [r for r in active_refs if r not in cited],
        "grounding_rate": round(len(grounded) / len(cited), 3) if cited else 0.0,
        "coverage_rate": round(len(grounded) / len(active_refs), 3) if active_refs else 0.0,
    }


def format_paper_line(p: dict[str, Any], abstract_chars: int = 0) -> str:
    authors = ", ".join(p.get("authors", [])[:3]) or "Unknown authors"
    if len(p.get("authors", [])) > 3:
        authors += " et al."
    line = (
        f"[{p.get('ref')}] {clean_text(p.get('title'))} - {authors} ({p.get('year') or 'n.d.'}). "
        f"{p.get('venue') or p.get('source')}. Citations: {p.get('citations', 0)}."
    )
    if abstract_chars and p.get("abstract"):
        line += f"\n    Abstract: {(clean_text(p['abstract']) or '')[:abstract_chars]}"
    return line


def bibliography(text: str, store: dict[str, dict[str, Any]]) -> str:
    """Reference list for the refs actually cited in `text`."""
    by_ref = {p["ref"]: p for p in store.values() if p.get("ref")}
    lines = []
    for ref in check_citations(text, store)["cited"]:
        p = by_ref.get(ref)
        if not p:
            continue
        authors = ", ".join(p.get("authors", [])[:6]) or "Unknown authors"
        link = f"https://doi.org/{p['doi']}" if p.get("doi") else (p.get("url") or "")
        lines.append(
            f"- **[{ref}]** {authors} ({p.get('year') or 'n.d.'}). *{p.get('title')}*. "
            f"{p.get('venue') or p.get('source')}. {link}".rstrip()
        )
    return "\n".join(lines)
