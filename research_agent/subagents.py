"""The specialist subagents the Research Lead calls as tools.

- search:  a Haiku agent with one tool per database. It picks databases and
           short queries for its sub-question; results are collected in its
           own state, then ranked here in plain Python.
- analyst: a Sonnet call with structured output (six real analysis sections).
- writer:  an Opus call that writes the review, citing papers as [P<n>].
- critic:  a Sonnet call returning a numeric rubric, combined with a
           deterministic citation check.

Each `run_*` function is what a lead tool calls; tests replace them with stubs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from research_agent import models, papers as P, relevance
from research_agent.config import get_settings
from research_agent.sources import SOURCES, SourceUnavailable


# ═══ Search subagent ═════════════════════════════════════════════════════

def _merge_found(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    return [*(existing or []), *(new or [])]


class SearchState(AgentState):
    found: Annotated[list[dict[str, Any]], _merge_found]
    sources_used: NotRequired[Annotated[list[str], _merge_found]]


def _emit_source(source: str, query: str, count: int) -> None:
    """Report a database result to the UI's activity feed (custom stream event)."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"agent": "search", "event": "source", "source": source,
                             "query": query, "count": count})
    except Exception:
        pass


def _make_source_tool(name: str, description: str):
    @tool(name, description=description)
    def _search(query: str, runtime: ToolRuntime) -> Command:
        limit = get_settings().results_per_source
        try:
            results = SOURCES[name](query, limit)  # looked up per call so tests can swap it
        except SourceUnavailable as exc:
            text = f"{name} is not configured: {exc}"
            results = []
        except Exception as exc:  # network errors go back to the model as text
            text = f"{name} search failed ({type(exc).__name__}: {exc}). Try another database."
            results = []
        else:
            _emit_source(name, query, len(results))
            preview = "\n".join(
                f"- {p.title} ({p.year or 'n.d.'}, {p.citations} citations)" for p in results[:8]
            )
            text = f"{len(results)} results from {name} for '{query}'.\n{preview}"
        return Command(update={
            "found": [p.model_dump() for p in results],
            "sources_used": [name],
            "messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)],
        })

    return _search


SEARCH_TOOLS = [
    _make_source_tool("semantic_scholar", "Search Semantic Scholar (all fields, has citation counts and abstracts). Query: 3-6 keywords."),
    _make_source_tool("arxiv", "Search arXiv preprints (CS, physics, maths, quantitative biology, statistics). Query: 3-6 keywords."),
    _make_source_tool("openalex", "Search OpenAlex (250M+ works, all fields, citation counts). Query: 3-6 keywords."),
    _make_source_tool("crossref", "Search Crossref DOI metadata (journals and proceedings; abstracts often missing). Query: 3-6 keywords."),
    _make_source_tool("pubmed", "Search PubMed (biomedical and life sciences only). Query: 3-6 keywords or MeSH terms."),
    _make_source_tool("core", "Search CORE open-access papers (all fields). Query: 3-6 keywords."),
]

SEARCH_PROMPT = """You find academic papers for one research sub-question.

Choose the 2-4 databases that fit the field (PubMed only for biomedical topics,
arXiv for CS/physics/maths preprints, Semantic Scholar and OpenAlex for almost
anything). Use short keyword queries of 3-6 words, not full sentences. Call
independent searches in parallel. If a search returns little, try one different
phrasing or database. Stop once you have enough relevant results; you do not
need to read every result.

Finish with two or three sentences on what you found and any gaps in coverage.
Do not list the papers: they are collected automatically."""


def build_search_agent(model=None):
    s = get_settings()
    return create_agent(
        model or models.search_model(s),
        tools=SEARCH_TOOLS,
        system_prompt=SEARCH_PROMPT,
        state_schema=SearchState,
        middleware=[
            ToolCallLimitMiddleware(run_limit=s.max_search_tool_calls, exit_behavior="end"),
            ModelCallLimitMiddleware(run_limit=s.max_search_tool_calls + 2, exit_behavior="end"),
        ],
        name="search_subagent",
    )


@lru_cache(maxsize=1)
def search_agent():
    return build_search_agent()


def run_search(sub_question: str, agent=None) -> tuple[list[P.Paper], str, list[str]]:
    """Run the search subagent and rank what it found. Returns (papers, summary, sources)."""
    s = get_settings()
    result = (agent or search_agent()).invoke({"messages": [HumanMessage(sub_question)], "found": []})
    found = P.dedupe([P.Paper(**p) for p in result.get("found", [])])
    top, note = relevance.keep_relevant(sub_question, found, s)
    last = result["messages"][-1]
    summary = last.text if hasattr(last, "text") else str(last.content)
    sources = sorted(set(result.get("sources_used", [])))
    if not summary.strip() or "limit" in summary.lower() and "exceeded" in summary.lower():
        # The searcher used its tool-call budget before writing a note.
        summary = f"Searched {', '.join(sources) or 'no databases'}" + (
            "." if note else f"; kept the {len(top)} most relevant papers.")
    return top, f"{note} {summary}".strip(), sources


# ═══ Analyst ═════════════════════════════════════════════════════════════

class Theme(BaseModel):
    title: str = Field(description="Specific theme name, not a generic label")
    summary: str = Field(description="2-3 sentences on what the papers found")
    refs: list[str] = Field(description="Paper refs such as P3 that support the theme")


class LiteratureAnalysis(BaseModel):
    """Six analysis sections. Lists of strings only: no dict fields, which
    structured outputs can return empty."""
    themes: list[Theme]
    contradictions: list[str] = Field(description="Each item: 'P2 found X while P5 found Y, likely because Z'. Empty if the field agrees.")
    methodology: list[str] = Field(description="Strengths and weaknesses of methods, citing refs")
    trends: list[str] = Field(description="How the work changed over time, citing refs")
    limitations: list[str] = Field(description="Most to least severe limitations of this body of work")
    gaps: list[str] = Field(description="Open questions, each with a one-sentence study that could address it")


ANALYST_PROMPT = """You are a senior research analyst. Analyse ONLY the papers listed;
cite them by ref, e.g. [P4]. Be specific and critical: never write "some studies".
If the abstracts don't support a claim, leave it out."""


def run_analyst(topic: str, store: dict[str, dict[str, Any]], focus: str = "") -> LiteratureAnalysis:
    papers = P.active_papers(store)
    listing = "\n".join(P.format_paper_line(p, abstract_chars=get_settings().analyst_abstract_chars) for p in papers)
    prompt = f"Topic: {topic}\n{('Focus: ' + focus) if focus else ''}\n\nPapers:\n{listing}"
    llm = models.structured(models.analyst_model(), LiteratureAnalysis)
    return llm.invoke([SystemMessage(ANALYST_PROMPT), HumanMessage(prompt)])


def analysis_to_text(analysis: dict[str, Any]) -> str:
    out = ["THEMES"]
    for t in analysis.get("themes", []):
        out.append(f"- {t['title']}: {t['summary']} ({', '.join(t.get('refs', []))})")
    for key in ("contradictions", "methodology", "trends", "limitations", "gaps"):
        out.append(key.upper())
        out.extend(f"- {item}" for item in analysis.get(key, []) or ["(none)"])
    return "\n".join(out)


# ═══ Writer ══════════════════════════════════════════════════════════════

WRITER_PROMPT = """You write critical, synthesised literature reviews in Markdown.

Rules:
- Cite ONLY papers from the list, using their refs in square brackets, e.g. [P3] or [P3][P7].
  Use this exact form every time, also when revising: not (P3) or P3.
  Never invent a paper, author, number or finding that is not in the list.
- Organise by theme, not paper by paper. Compare and contrast; point out disagreements,
  weak methods and gaps.
- Sections: title, introduction, thematic sections, discussion of contradictions and
  limitations, open problems, conclusion. No reference list: it is added automatically.
- Aim for {words} words unless the instructions say otherwise."""


def run_writer(topic: str, store: dict[str, dict[str, Any]], analysis: dict[str, Any] | None,
               instructions: str, previous_draft: str = "", critique: dict[str, Any] | None = None,
               ) -> tuple[str, dict[str, Any] | None]:
    """Returns the draft and, when the claim check ran, what it found per cited
    sentence (shown to the reader). The check is skipped with VERIFY_CLAIMS=0."""
    papers = P.active_papers(store)
    listing = "\n".join(P.format_paper_line(p, abstract_chars=get_settings().writer_abstract_chars) for p in papers)
    parts = [f"Topic: {topic}", f"Instructions from the research lead: {instructions or 'none'}"]
    if analysis:
        parts.append("Analysis:\n" + analysis_to_text(analysis))
    if previous_draft and critique:
        parts.append("This is a revision. Reviewer feedback to address:\n"
                     + "\n".join(f"- {i}" for i in critique.get("issues", []))
                     + "\n\nPrevious draft:\n" + previous_draft)
    parts.append("Papers:\n" + listing)
    s = get_settings()
    reply = models.writer_model().invoke([SystemMessage(WRITER_PROMPT.format(words=s.review_words)), HumanMessage("\n\n".join(parts))])
    draft = P.normalize_citations(reply.text, {p["ref"] for p in papers if p.get("ref")})
    if not s.verify_claims:
        return draft, None
    return _verify_draft(draft, store, s)


def _verify_draft(draft: str, store: dict[str, dict[str, Any]], s) -> tuple[str, dict[str, Any] | None]:
    """Rewrite or remove sentences that claim more than their cited papers say.
    A failed check keeps the unverified draft rather than losing the review."""
    from research_agent import grounding as G
    try:
        fixed, report = G.fix_unsupported(draft, store, grader=models.verifier_model(s),
                                          fixer=models.fixer_model(s), settings=s)
    except Exception as exc:  # noqa: BLE001 - the draft is still usable
        _emit_writer({"event": "verify_failed", "error": type(exc).__name__})
        return draft, None
    sentences = report.pop("sentences", [])
    _emit_writer({"event": "verified", **report})
    return fixed, {"sentences": sentences, "counts": G.status_counts(sentences), **report}


def _emit_writer(payload: dict[str, Any]) -> None:
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"agent": "writer", **payload})
    except Exception:  # noqa: BLE001 - outside a graph run there is no stream
        pass


# ═══ Critic ══════════════════════════════════════════════════════════════

class Rubric(BaseModel):
    # Verdict and scores first, issues last: if a reply runs long, the part the
    # run depends on is already written (a cut-off critique once failed a run).
    verdict: Literal["accept", "revise", "research_more"]
    coverage: int = Field(description="1-5: Covers the main themes of the topic and the retrieved papers")
    grounding: int = Field(description="1-5: Claims are supported by the cited papers' abstracts")
    synthesis: int = Field(description="1-5: Compares and connects papers instead of summarising one by one")
    critical_depth: int = Field(description="1-5: Discusses contradictions, method quality, limitations")
    structure: int = Field(description="1-5: Clear organisation and readable prose")
    missing_topics: list[str] = Field(description="Sub-topics that need more papers, phrased as search questions. Empty if none.")
    issues: list[str] = Field(description="At most 5 specific, actionable problems, most important first, one sentence each")


CRITIC_PROMPT = """You are a strict peer reviewer of literature reviews. Score each
criterion from 1 (poor) to 5 (excellent) using the paper list as ground truth.
Choose "research_more" only when an important sub-topic has no papers at all,
"revise" when the writing needs fixes, and "accept" when every score is 4 or more."""


def run_critic(topic: str, store: dict[str, dict[str, Any]], draft: str) -> dict[str, Any]:
    papers = P.active_papers(store)
    listing = "\n".join(P.format_paper_line(p, abstract_chars=get_settings().critic_abstract_chars) for p in papers)
    llm = models.structured(models.critic_model(), Rubric)
    rubric: Rubric = llm.invoke([
        SystemMessage(CRITIC_PROMPT),
        HumanMessage(f"Topic: {topic}\n\nPapers:\n{listing}\n\nDraft review:\n{draft}"),
    ])
    citations = P.check_citations(draft, store)
    result = rubric.model_dump()
    result["citation_check"] = citations
    # Citations to papers that don't exist override the model's verdict.
    if citations["unknown_refs"] or citations["excluded_refs_cited"]:
        result["verdict"] = "revise"
        result["issues"].insert(0, "Remove or fix citations that are not in the paper list: "
                                + ", ".join(citations["unknown_refs"] + citations["excluded_refs_cited"]))
    keys = ("coverage", "grounding", "synthesis", "critical_depth", "structure")
    for k in keys:  # structured outputs can't enforce min/max, so clamp here
        result[k] = max(1, min(5, int(result[k])))
    scores = [result[k] for k in keys]
    result["mean_score"] = round(sum(scores) / len(scores), 2)
    return result
