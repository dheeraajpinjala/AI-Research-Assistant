"""Optional disk cache for search results (SEARCH_CACHE=1).

A search costs the search subagents' model calls (about a fifth of a Groq run)
and returns slightly different papers each time. With the cache on, the n-th
`research` call for a topic returns the same papers as last time, however the
lead words its sub-questions, without calling a model. So:

- eval comparisons hold the papers fixed and measure only the change under test;
- re-running a topic after a fix spends tokens only on analysis, writing and critique.

The evals turn it on (python -m evals.run_evals --fresh-search to turn it off).
The web UI leaves it off, so a person always gets a fresh search.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from research_agent import papers as P
from research_agent.config import get_settings

# (sub-question, papers, searcher's note, databases used) for each sub-question of one research call
CallResult = list[tuple[str, list[P.Paper], str, list[str]]]


def enabled() -> bool:
    return os.getenv("SEARCH_CACHE", "0") == "1"


def cache_dir() -> Path:
    return Path(os.getenv("SEARCH_CACHE_DIR", ".cache/search"))


def cache_path(topic: str, call_index: int) -> Path:
    """Same topic, same call number and the same retrieval settings give the same file."""
    s = get_settings()
    parts = [" ".join(topic.lower().split()), str(call_index), s.provider, s.search_model,
             str(s.papers_per_question), str(s.results_per_source), str(s.min_year)]
    if s.relevance_check:  # a different keep rule gives different papers
        parts += ["relevance", s.relevance_model, str(s.relevance_candidates), str(s.papers_ceiling), str(s.papers_floor)]
    return cache_dir() / f"{hashlib.sha256(chr(10).join(parts).encode()).hexdigest()[:24]}.json"


def load(topic: str, call_index: int) -> CallResult | None:
    if not enabled():
        return None
    path = cache_path(topic, call_index)
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return [(r["question"], [P.Paper(**p) for p in r["papers"]], r["summary"] + " (cached search)", r["sources"])
            for r in data["results"]]


def save(topic: str, call_index: int, results: CallResult) -> None:
    if not enabled() or not any(papers for _, papers, _, _ in results):
        return  # don't pin an empty result (often a rate limit or an outage)
    path = cache_path(topic, call_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"topic": topic, "call": call_index, "results": [
        {"question": q, "summary": s, "sources": src, "papers": [p.model_dump() for p in papers]}
        for q, papers, s, src in results]}, indent=1))


def seed(topic: str, papers: list[P.Paper], note: str) -> Path:
    """Pin a topic's first research call to these papers (for example, the papers an
    earlier experiment found), so a rerun is compared on exactly the same papers."""
    clean = [p.model_copy(update={"ref": None, "excluded": False, "found_by": []}) for p in papers]
    path = cache_path(topic, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"topic": topic, "call": 0, "seeded": True, "results": [
        {"question": topic, "summary": note, "sources": sorted({p.source for p in clean}),
         "papers": [p.model_dump() for p in clean]}]}, indent=1))
    return path
