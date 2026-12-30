"""Retrieval baseline: how many landmark papers does the search find, and how many
survive today's fixed top-k cut? No AI model is called; it costs nothing.

For each topic with a landmark list (evals/topics.py KEY_PAPERS) it asks the same
three sub-questions Demo asks, queries the databases directly, ranks each
sub-question's results with the app's own `rank`, and reports:

  search recall  share of landmark papers among everything the databases returned
  kept recall    share that survive the top-k cut (4 per sub-question in Live, 8 in Demo)
  rank           where each landmark landed in its best sub-question's ranking

Raw search results are cached under .cache/retrieval_baseline/ so reruns are free,
and every candidate is written to .cache/retrieval_baseline/candidates.json for
relevance labelling later.

    .venv/bin/python -m evals.retrieval_baseline                 # openalex, arxiv, crossref
    .venv/bin/python -m evals.retrieval_baseline --sources openalex arxiv crossref semantic_scholar
    .venv/bin/python -m evals.retrieval_baseline --refresh       # ignore the cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from evals.run_evals import _norm
from evals.topics import KEY_PAPERS
from research_agent import papers as P
from research_agent.demo import _sub_questions
from research_agent.papers import Paper
from research_agent.sources import SOURCES

CACHE = Path(".cache/retrieval_baseline")
LIVE_KEEP, DEMO_KEEP = 4, 8


def search(source: str, query: str, limit: int, refresh: bool) -> tuple[list[Paper], str | None]:
    """One database query, cached on disk. Returns (papers, error)."""
    key = hashlib.sha1(f"{source}|{query}|{limit}".encode()).hexdigest()[:16]
    path = CACHE / "raw" / f"{source}-{key}.json"
    if path.exists() and not refresh:
        data = json.loads(path.read_text())
        return [Paper(**p) for p in data["papers"]], data.get("error")
    try:
        found, error = SOURCES[source](query, limit), None
    except Exception as exc:  # a failed database is a finding, not a crash
        found, error = [], f"{type(exc).__name__}: {exc}"[:200]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"papers": [p.model_dump() for p in found], "error": error}))
    return found, error


def landmark_of(title: str, wanted: list[str]) -> str | None:
    t = _norm(title)
    return next((w for w in wanted if _norm(w) in t), None)


def run_topic(topic: str, sources: list[str], limit: int, refresh: bool) -> dict:
    wanted = KEY_PAPERS[topic]
    per_source: dict[str, int] = {s: 0 for s in sources}
    errors: dict[str, str] = {}
    candidates: dict[str, dict] = {}   # paper_key -> record
    hits: dict[str, dict] = {}         # landmark -> best placement

    for sq in _sub_questions(topic):
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            results = list(pool.map(lambda s: (s, *search(s, sq, limit, refresh)), sources))
        found: list[Paper] = []
        for source, papers, error in results:
            per_source[source] += len(papers)
            if error:
                errors[source] = error
            found.extend(papers)
        ranked = P.rank(sq, P.dedupe(found), keep=10_000)

        for pos, paper in enumerate(ranked, 1):
            k = P.paper_key(paper)
            rec = candidates.setdefault(k, {
                "key": k, "title": paper.title, "year": paper.year, "citations": paper.citations,
                "source": paper.source, "doi": paper.doi, "url": paper.url,
                "abstract": (paper.abstract or "")[:1200], "placements": [],
            })
            rec["placements"].append({"sub_question": sq, "rank": pos, "of": len(ranked),
                                      "relevance": paper.relevance})
            lm = landmark_of(paper.title, wanted)
            if lm and (lm not in hits or pos < hits[lm]["rank"]):
                hits[lm] = {"rank": pos, "of": len(ranked), "sub_question": sq,
                            "relevance": paper.relevance, "citations": paper.citations,
                            "source": paper.source, "title": paper.title}

    for rec in candidates.values():
        best = min(p["rank"] for p in rec["placements"])
        rec["kept_live"] = best <= LIVE_KEEP
        rec["kept_demo"] = best <= DEMO_KEEP

    found_n = len(hits)
    live_n = sum(1 for h in hits.values() if h["rank"] <= LIVE_KEEP)
    demo_n = sum(1 for h in hits.values() if h["rank"] <= DEMO_KEEP)
    return {
        "topic": topic, "landmarks": len(wanted), "per_source": per_source, "errors": errors,
        "candidates": len(candidates),
        "kept_live": sum(r["kept_live"] for r in candidates.values()),
        "kept_demo": sum(r["kept_demo"] for r in candidates.values()),
        "search_recall": found_n / len(wanted),
        "live_recall": live_n / len(wanted),
        "demo_recall": demo_n / len(wanted),
        "hits": hits, "missing": [w for w in wanted if w not in hits],
        "papers": list(candidates.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", nargs="+", default=["openalex", "arxiv", "crossref"],
                    choices=sorted(SOURCES))
    ap.add_argument("--limit", type=int, default=15, help="results per database per query")
    ap.add_argument("--refresh", action="store_true", help="ignore cached search results")
    args = ap.parse_args()
    load_dotenv()
    if "openalex" in args.sources and not os.getenv("OPENALEX_API_KEY"):
        print("note: OPENALEX_API_KEY is not set; OpenAlex may return little or nothing.\n")

    reports = [run_topic(t, args.sources, args.limit, args.refresh) for t in KEY_PAPERS]

    print(f"{'topic':<44} {'cand':>4} {'search':>7} {'kept8':>6} {'kept4':>6}")
    for r in reports:
        print(f"{r['topic'][:44]:<44} {r['candidates']:>4} "
              f"{r['search_recall']:>7.0%} {r['demo_recall']:>6.0%} {r['live_recall']:>6.0%}")
    total = sum(r["landmarks"] for r in reports)
    for label, k in (("search", "search_recall"), ("kept8", "demo_recall"), ("kept4", "live_recall")):
        n = sum(round(r[k] * r["landmarks"]) for r in reports)
        print(f"  {label:<7} {n}/{total} landmark papers")

    print("\nLandmarks found, with their best rank (rank / candidates in that sub-question):")
    for r in reports:
        for lm, h in r["hits"].items():
            print(f"  {h['rank']:>3}/{h['of']:<3} rel {h['relevance']:.2f}  cites {h['citations']:>6}  "
                  f"{h['source']:<9} {lm[:60]}")
        for lm in r["missing"]:
            print(f"    -- not returned by any database: {lm[:70]}")

    errs = {s: e for r in reports for s, e in r["errors"].items()}
    if errs:
        print("\nDatabase errors:", *(f"  {s}: {e}" for s, e in errs.items()), sep="\n")

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "candidates.json"
    out.write_text(json.dumps(reports, indent=1))
    print(f"\nAll {sum(r['candidates'] for r in reports)} candidates saved to {out}")


if __name__ == "__main__":
    main()
