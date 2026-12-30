"""Demo backend: the real agent graph and middleware, without model calls.

Served as the `research_lead_demo` graph so the web UI can be developed and
shown without a Claude key or API cost:

- DemoLeadModel  a scripted stand-in for the lead model that follows the usual
                 plan -> parallel research -> list -> analyse -> write -> critique path
- run_search     REAL database searches (OpenAlex, arXiv, Crossref) and the real
                 ranking, just without the Haiku agent choosing databases
- run_analyst / run_writer / run_critic
                 templates filled from paper metadata; every output says it is a demo

Nothing produced here should be presented as a real review.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_agent import papers as P
from research_agent.config import get_settings
from research_agent.sources import SOURCES
from research_agent.subagents import LiteratureAnalysis, Theme, _emit_source

DEMO_NOTE = "Demo mode: no language model was called."
DEMO_SOURCES = ("openalex", "arxiv", "crossref")
DEMO_PAPERS_PER_QUESTION = 8


# ── Scripted lead ─────────────────────────────────────────────────────────

def _sub_questions(topic: str) -> list[str]:
    return [topic, f"{topic} methods and benchmarks", f"{topic} limitations and open problems"]


MAX_DEMO_RESEARCH = 3  # the first search plus two "search for more papers" rounds
_MORE_PAPERS = re.compile(r"wants more papers before writing:\s*(.+?)\.(?:\s+Also exclude|\s+Research this|\s*$)", re.S)


def more_papers_request(rejection: str) -> str | None:
    """What the reader asked to search for, from the UI's "Search for more papers" message."""
    m = _MORE_PAPERS.search(rejection)
    return m.group(1).strip() or None if m else None


class DemoLeadModel(BaseChatModel):
    """Decides the next step from which tools have already run in this thread."""

    @property
    def _llm_type(self) -> str:
        return "demo-lead"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        topic = next((str(m.content).removeprefix("Write a literature review on: ")
                      for m in messages if m.type == "human"), "the topic")
        done = [m for m in messages if isinstance(m, ToolMessage)]
        names = [m.name for m in done]
        step = len([m for m in messages if m.type == "ai"])

        def calls(*items: tuple[str, dict]) -> AIMessage:
            return AIMessage("", tool_calls=[
                {"name": n, "args": a, "id": f"demo_{step}_{i}", "type": "tool_call"}
                for i, (n, a) in enumerate(items)])

        qs = _sub_questions(topic)
        last = done[-1] if done else None
        rejected = [m for m in done if m.name == "write_review" and m.status == "error"]
        # The plan in the UI is kept by the tools (lead.plan_todos), as in a live run.
        if last is not None and last.name == "write_review" and last.status == "error":
            wanted = more_papers_request(str(last.content))
            if wanted and names.count("research") < MAX_DEMO_RESEARCH:
                msg = calls(("research", {"sub_questions": [wanted]}))
            else:
                msg = AIMessage(f"Stopped before writing, as the reader asked. ({DEMO_NOTE})")
        elif last is not None and last.name == "research" and rejected:
            # More papers were found for the reader: ask for approval again.
            msg = calls(("write_review", {"instructions": "Organise by sub-question; flag gaps."}))
        elif "research" not in names:
            msg = calls(("research", {"sub_questions": qs}))
        elif "analyze_literature" not in names:
            msg = calls(("analyze_literature", {}))
        elif "write_review" not in names:
            msg = calls(("write_review", {"instructions": "Organise by sub-question; flag gaps."}))
        elif "critique_review" not in names:
            msg = calls(("critique_review", {}))
        else:
            msg = AIMessage(f"Finished the demo review of **{topic}**. The paper list and "
                            f"references are real search results; the review text and scores "
                            f"are templates. {DEMO_NOTE} Switch to Live mode for a real review.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


# ── Subagent stand-ins ────────────────────────────────────────────────────

def run_search(sub_question: str) -> tuple[list[P.Paper], str, list[str]]:
    s = get_settings()

    def one(name: str) -> tuple[str, list[P.Paper]]:
        try:
            return name, SOURCES[name](sub_question, s.results_per_source)
        except Exception:
            return name, []

    with ThreadPoolExecutor(max_workers=len(DEMO_SOURCES)) as pool:
        results = list(pool.map(one, DEMO_SOURCES))
    found: list[P.Paper] = []
    used = []
    for name, batch in results:
        _emit_source(name, sub_question, len(batch))
        if batch:
            used.append(name)
            found.extend(batch)
    # Demo calls no model, so a longer list costs nothing (live Groq runs keep fewer to save tokens).
    keep = max(s.papers_per_question, DEMO_PAPERS_PER_QUESTION)
    top = P.rank(sub_question, P.dedupe(found), keep=keep, min_year=s.min_year)
    return top, f"Searched {', '.join(DEMO_SOURCES)} directly. {DEMO_NOTE}", used


def run_analyst(topic: str, store: dict[str, dict[str, Any]], focus: str = "") -> LiteratureAnalysis:
    papers = P.active_papers(store)
    by_q: dict[str, list[str]] = {}
    for p in papers:
        for q in p.get("found_by") or ["other"]:
            by_q.setdefault(q, []).append(p["ref"])
    years = sorted(p["year"] for p in papers if p.get("year"))
    themes = [Theme(title=q, summary=f"{len(refs)} papers matched this sub-question. {DEMO_NOTE}", refs=refs)
              for q, refs in by_q.items()]
    trend = (f"Retrieved papers span {years[0]}-{years[-1]}." if years else "No publication years available.")
    return LiteratureAnalysis(
        themes=themes, contradictions=[], methodology=[DEMO_NOTE], trends=[trend],
        limitations=[f"{DEMO_NOTE} Limitations need a model to read the abstracts."],
        gaps=[f"{DEMO_NOTE} Gaps need a model to read the abstracts."],
    )


def _first_sentence(text: str | None) -> str:
    if not text:
        return "No abstract available."
    text = " ".join(text.split())
    end = text.find(". ")
    return (text[: end + 1] if 0 < end < 300 else text[:300].rstrip() + "…")


def run_writer(topic: str, store: dict[str, dict[str, Any]], analysis: dict[str, Any] | None,
               instructions: str, previous_draft: str = "", critique: dict[str, Any] | None = None,
               ) -> tuple[str, dict[str, Any]]:
    draft = _demo_draft(topic, store)
    return draft, _demo_verification(draft, store)


def _demo_verification(draft: str, store: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """No model in Demo mode, so only code checks: a sentence that quotes its
    paper's abstract word for word is supported; one with numbers the paper
    doesn't contain is partly supported; anything else is unchecked."""
    from research_agent import grounding as G
    by_ref = G.papers_by_ref(store)
    sentences = []
    for c in G.extract_claims(draft):
        abstract = " ".join(" ".join(((by_ref.get(r) or {}).get("abstract") or "").split()) for r in c.refs)
        quoted = c.text.split("]: ", 1)[-1].strip().rstrip(".…")
        if missing := G.missing_numbers(c, by_ref):
            status, reason = "partly", f"numbers not in the cited paper: {', '.join(missing)}"
        elif len(quoted) > 20 and quoted in abstract:
            status, reason = "supported", "Quotes the paper's abstract word for word (code check)."
        else:
            status, reason = "unchecked", "Demo mode runs no model, so this sentence wasn't checked."
        sentences.append({"text": c.text, "refs": c.refs, "status": status, "reason": reason})
    return {"sentences": sentences, "counts": G.status_counts(sentences), "claims": len(sentences),
            "flagged": 0, "fixed": 0, "deleted": 0, "demo": True}


def _demo_draft(topic: str, store: dict[str, dict[str, Any]]) -> str:
    papers = P.active_papers(store)
    sections: dict[str, list[dict]] = {}
    for p in papers:
        sections.setdefault((p.get("found_by") or ["Other"])[0], []).append(p)
    out = [f"# {topic}: demo review", "",
           f"> **{DEMO_NOTE}** This page is a template filled from the metadata of real search "
           "results, to show the interface. Run in Live mode for an actual literature review.", "",
           "## Introduction", "",
           f"The search agents retrieved {len(papers)} papers across {len(sections)} sub-questions."]
    for q, items in sections.items():
        out += ["", f"## {q[:1].upper() + q[1:]}", ""]
        for p in items:
            out.append(f"- **{p['title']}** ({p.get('year') or 'n.d.'}) [{p['ref']}]: "
                       f"{_first_sentence(p.get('abstract'))}")
    out += ["", "## Conclusion", "", f"{DEMO_NOTE} A real run would synthesise these sources."]
    return "\n".join(out)


def run_critic(topic: str, store: dict[str, dict[str, Any]], draft: str) -> dict[str, Any]:
    check = P.check_citations(draft, store)
    to_score = lambda rate: max(1, min(5, round(1 + 4 * rate)))
    result = {
        "coverage": to_score(check["coverage_rate"]),
        "grounding": to_score(check["grounding_rate"]),
        "synthesis": 1, "critical_depth": 1, "structure": 3,
        "issues": [f"{DEMO_NOTE} Synthesis and critical depth are not assessed in demo mode;"
                   " coverage and grounding come from the citation check."],
        "missing_topics": [], "verdict": "accept", "citation_check": check,
    }
    keys = ("coverage", "grounding", "synthesis", "critical_depth", "structure")
    result["mean_score"] = round(sum(result[k] for k in keys) / len(keys), 2)
    return result
