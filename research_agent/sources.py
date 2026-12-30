"""Academic database clients.

Each database has a `parse_*` function (pure, tested offline against sample
payloads) and a `search_*` function that does the HTTP call. All searches
share one retrying GET helper, so there are no fixed sleeps anywhere.

Optional keys (read from the environment, never from graph state):
- S2_API_KEY       Semantic Scholar: higher rate limits
- CORE_API_KEY     CORE: required, otherwise CORE is skipped
- OPENALEX_API_KEY OpenAlex key (free at openalex.org/settings/api); required since
                   Feb 2026 beyond a tiny shared daily budget per IP address
- OPENALEX_MAILTO  OpenAlex "polite pool" contact address
- NCBI_API_KEY     PubMed: higher rate limits
"""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable

import httpx

from research_agent.papers import Paper

USER_AGENT = "multi-agent-research-assistant/2.0 (+https://github.com/dheeraajpinjala/AI-Research-Assistant)"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)


class SourceUnavailable(RuntimeError):
    """Raised when a database is not configured (e.g. CORE without a key)."""


def _get(url: str, *, params: dict[str, Any], headers: dict[str, str] | None = None,
         retries: int = 3) -> httpx.Response:
    """GET with exponential backoff on 429 and 5xx, honouring Retry-After."""
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    delay = 1.0
    for attempt in range(retries + 1):
        try:
            resp = httpx.get(url, params=params, headers=hdrs, timeout=TIMEOUT, follow_redirects=True)
        except httpx.TransportError:
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == retries:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
            time.sleep(min(wait, 30.0))
            delay *= 2
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError("unreachable")


# ── Semantic Scholar ──────────────────────────────────────────────────────

def parse_semantic_scholar(data: dict[str, Any]) -> list[Paper]:
    papers = []
    for p in data.get("data") or []:
        if not p.get("title"):
            continue
        papers.append(Paper(
            title=p["title"],
            authors=[a.get("name") for a in p.get("authors") or [] if a.get("name")],
            year=p.get("year"),
            abstract=p.get("abstract"),
            venue=p.get("venue") or None,
            citations=p.get("citationCount") or 0,
            doi=(p.get("externalIds") or {}).get("DOI"),
            url=p.get("url") or f"https://www.semanticscholar.org/paper/{p.get('paperId')}",
            source="Semantic Scholar",
        ))
    return papers


def search_semantic_scholar(query: str, limit: int = 20) -> list[Paper]:
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else None
    resp = _get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={"query": query, "limit": limit,
                "fields": "title,authors,year,abstract,citationCount,externalIds,venue,url"},
        headers=headers,
    )
    return parse_semantic_scholar(resp.json())


# ── arXiv ─────────────────────────────────────────────────────────────────

_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def parse_arxiv(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("a:entry", _ATOM):
        title = " ".join((entry.findtext("a:title", "", _ATOM) or "").split())
        if not title:
            continue
        published = entry.findtext("a:published", "", _ATOM) or ""
        abs_url = entry.findtext("a:id", "", _ATOM) or None
        papers.append(Paper(
            title=title,
            authors=[a.findtext("a:name", "", _ATOM) for a in entry.findall("a:author", _ATOM)],
            year=int(published[:4]) if published[:4].isdigit() else None,
            abstract=" ".join((entry.findtext("a:summary", "", _ATOM) or "").split()) or None,
            venue="arXiv",
            doi=entry.findtext("arxiv:doi", None, _ATOM),
            url=abs_url,
            source="arXiv",
        ))
    return papers


def search_arxiv(query: str, limit: int = 20) -> list[Paper]:
    resp = _get(
        "https://export.arxiv.org/api/query",
        params={"search_query": f"all:{query}", "start": 0, "max_results": limit,
                "sortBy": "relevance", "sortOrder": "descending"},
    )
    return parse_arxiv(resp.text)


# ── OpenAlex ──────────────────────────────────────────────────────────────

def _openalex_abstract(inverted: dict[str, list[int]] | None) -> str | None:
    if not inverted:
        return None
    positions = {i: word for word, idxs in inverted.items() for i in idxs}
    return " ".join(positions[i] for i in sorted(positions)) or None


def parse_openalex(data: dict[str, Any]) -> list[Paper]:
    papers = []
    for w in data.get("results") or []:
        if not w or not w.get("title"):
            continue
        source = ((w.get("primary_location") or {}).get("source") or {})
        doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
        papers.append(Paper(
            title=w["title"],
            authors=[a["author"]["display_name"] for a in w.get("authorships") or []
                     if (a.get("author") or {}).get("display_name")],
            year=w.get("publication_year"),
            abstract=_openalex_abstract(w.get("abstract_inverted_index")),
            venue=source.get("display_name"),
            citations=w.get("cited_by_count") or 0,
            doi=doi,
            url=w.get("doi") or w.get("id"),
            source="OpenAlex",
        ))
    return papers


def search_openalex(query: str, limit: int = 20) -> list[Paper]:
    params: dict[str, Any] = {"search": query, "per_page": limit}
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    if os.getenv("OPENALEX_MAILTO"):
        params["mailto"] = os.environ["OPENALEX_MAILTO"]
    resp = _get("https://api.openalex.org/works", params=params)
    return parse_openalex(resp.json())


# ── Crossref ──────────────────────────────────────────────────────────────

def parse_crossref(data: dict[str, Any]) -> list[Paper]:
    papers = []
    for item in (data.get("message") or {}).get("items") or []:
        title = (item.get("title") or [""])[0]
        if not title:
            continue
        parts = ((item.get("published") or item.get("issued") or {}).get("date-parts") or [[None]])[0]
        doi = item.get("DOI")
        papers.append(Paper(
            title=title,
            authors=[f"{a.get('given', '')} {a.get('family', '')}".strip()
                     for a in item.get("author") or [] if a.get("family")],
            year=parts[0] if parts and parts[0] else None,
            abstract=item.get("abstract"),
            venue=(item.get("container-title") or [None])[0],
            citations=item.get("is-referenced-by-count") or 0,
            doi=doi,
            url=f"https://doi.org/{doi}" if doi else None,
            source="Crossref",
        ))
    return papers


def search_crossref(query: str, limit: int = 20) -> list[Paper]:
    resp = _get(
        "https://api.crossref.org/works",
        params={"query": query, "rows": limit,
                "select": "DOI,title,author,published,issued,container-title,abstract,is-referenced-by-count"},
    )
    return parse_crossref(resp.json())


# ── PubMed ────────────────────────────────────────────────────────────────

def parse_pubmed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for article in root.findall(".//PubmedArticle"):
        title = "".join(article.find(".//ArticleTitle").itertext()) if article.find(".//ArticleTitle") is not None else ""
        if not title:
            continue
        authors = []
        for a in article.findall(".//Author"):
            last, first = a.findtext("LastName"), a.findtext("ForeName")
            if last:
                authors.append(f"{first} {last}".strip() if first else last)
        year_text = article.findtext(".//PubDate/Year") or (article.findtext(".//PubDate/MedlineDate") or "")[:4]
        abstract = " ".join("".join(el.itertext()) for el in article.findall(".//AbstractText")) or None
        pmid = article.findtext(".//PMID")
        doi = next((el.text for el in article.findall(".//ArticleId") if el.get("IdType") == "doi"), None)
        papers.append(Paper(
            title=title,
            authors=authors,
            year=int(year_text) if year_text.isdigit() else None,
            abstract=abstract,
            venue=article.findtext(".//Journal/Title"),
            doi=doi,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
            source="PubMed",
        ))
    return papers


def search_pubmed(query: str, limit: int = 15) -> list[Paper]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    key = {"api_key": os.environ["NCBI_API_KEY"]} if os.getenv("NCBI_API_KEY") else {}
    ids = _get(f"{base}/esearch.fcgi",
               params={"db": "pubmed", "term": query, "retmax": limit, "retmode": "json", **key}
               ).json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    resp = _get(f"{base}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **key})
    return parse_pubmed(resp.text)


# ── CORE (open access) ────────────────────────────────────────────────────

def parse_core(data: dict[str, Any]) -> list[Paper]:
    papers = []
    for w in data.get("results") or []:
        if not w.get("title"):
            continue
        papers.append(Paper(
            title=w["title"],
            authors=[a.get("name") for a in w.get("authors") or [] if a.get("name")],
            year=w.get("yearPublished"),
            abstract=w.get("abstract"),
            venue=w.get("publisher") or None,
            citations=w.get("citationCount") or 0,
            doi=w.get("doi"),
            url=w.get("downloadUrl") or (f"https://core.ac.uk/works/{w['id']}" if w.get("id") else None),
            source="CORE",
        ))
    return papers


def search_core(query: str, limit: int = 15) -> list[Paper]:
    key = os.getenv("CORE_API_KEY")
    if not key:
        raise SourceUnavailable("CORE needs CORE_API_KEY (free at https://core.ac.uk/services/api).")
    resp = _get("https://api.core.ac.uk/v3/search/works",
                params={"q": query, "limit": limit},
                headers={"Authorization": f"Bearer {key}"})
    return parse_core(resp.json())


SOURCES: dict[str, Callable[[str, int], list[Paper]]] = {
    "semantic_scholar": search_semantic_scholar,
    "arxiv": search_arxiv,
    "openalex": search_openalex,
    "crossref": search_crossref,
    "pubmed": search_pubmed,
    "core": search_core,
}
