"""The Research Lead: an Opus agent that calls specialist subagents as tools.

This is LangChain's "subagents" multi-agent pattern (the replacement for
`langgraph-supervisor`). The lead decides what to do next; nothing about the
order is hard-coded. Guard rails come from middleware:

- TodoListMiddleware            the lead writes and updates an explicit plan
- HumanInTheLoopMiddleware      pauses before `write_review` so a person can
                                approve, edit or reject the paper set
- ModelCallLimit/ToolCallLimit  hard caps on cost and loops
- ToolRetryMiddleware           retries flaky research calls once
- LeadWritesReviewGuard         sends the lead back to `write_review` if it
                                starts writing the review itself
- AnthropicPromptCachingMiddleware  caches the stable prompt prefix

`create_agent` compiles to a LangGraph graph, so checkpointing, interrupts and
streaming come from LangGraph, and every step is traced by LangSmith when
LANGSMITH_TRACING=true.
"""

from __future__ import annotations

from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
    hook_config,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langgraph.types import Command

from research_agent import models, papers as P, subagents
from research_agent.config import Settings, get_settings


class ResearchState(AgentState):
    topic: str
    papers: Annotated[dict[str, dict[str, Any]], P.merge_papers]
    analysis: NotRequired[dict[str, Any]]
    draft: NotRequired[str]
    critique: NotRequired[dict[str, Any]]
    # The claim check's result for each cited sentence of the current draft
    # (research_agent/grounding.py); None when the check didn't run.
    verification: NotRequired[dict[str, Any] | None]
    review_guard_nudges: NotRequired[int]


def _topic(runtime: ToolRuntime) -> str:
    return runtime.state.get("topic", "")


def _store(runtime: ToolRuntime) -> dict[str, dict[str, Any]]:
    return runtime.state.get("papers") or {}


def _impl(runtime: ToolRuntime, name: str):
    """The subagent implementation to use: the real ones, or the no-model demo
    ones when the graph was built with configurable research_backend="demo"."""
    if (runtime.config or {}).get("configurable", {}).get("research_backend") == "demo":
        from research_agent import demo
        return getattr(demo, name)
    return getattr(subagents, name)


def _emit(runtime: ToolRuntime, **event: Any) -> None:
    """Custom stream event for the UI's live activity feed."""
    try:
        runtime.stream_writer(event)
    except Exception:
        pass


def _reply(runtime: ToolRuntime, text: str, **updates: Any) -> Command:
    return Command(update={**updates, "messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)]})


# ── Lead tools ────────────────────────────────────────────────────────────

@tool
def research(sub_question: str, runtime: ToolRuntime) -> Command:
    """Send a search subagent to find papers for ONE focused sub-question.

    Call this several times in the same turn, one call per sub-question, so the
    searches run in parallel. Papers found are added to the shared paper list.
    """
    _emit(runtime, agent="search", event="started", question=sub_question)
    found, summary, sources = _impl(runtime, "run_search")(sub_question)
    _emit(runtime, agent="search", event="finished", question=sub_question,
          kept=len(found), sources=sources)
    for paper in found:
        paper.found_by = [sub_question]
    batch = {P.paper_key(p): p.model_dump(exclude={"ref"}) for p in found}
    titles = "\n".join(f"- {p.title} ({p.year or 'n.d.'})" for p in found)
    text = (f"Search for '{sub_question}' used {', '.join(sources) or 'no databases'} and kept "
            f"{len(found)} papers.\n{titles}\nSearcher's note: {summary}\n"
            "Call list_papers to see refs.")
    return _reply(runtime, text, papers=batch)


@tool
def list_papers(runtime: ToolRuntime) -> str:
    """List the papers collected so far, with their refs (P1, P2, ...)."""
    store = _store(runtime)
    active = P.active_papers(store)
    if not active:
        return "No papers collected yet."
    lines = [P.format_paper_line(p) + f" Relevance {p.get('relevance', 0):.2f}." for p in active]
    dropped = len(store) - len(active)
    return "\n".join(lines) + (f"\n({dropped} papers excluded)" if dropped else "")


@tool
def drop_papers(refs: list[str], reason: str, runtime: ToolRuntime) -> Command:
    """Exclude off-topic or low-quality papers by ref, e.g. ["P4", "P9"]."""
    store = _store(runtime)
    by_ref = {p.get("ref"): key for key, p in store.items()}
    hits = {by_ref[r]: {"excluded": True} for r in refs if r in by_ref}
    missing = [r for r in refs if r not in by_ref]
    text = f"Excluded {len(hits)} papers ({reason})." + (f" Unknown refs: {missing}" if missing else "")
    return _reply(runtime, text, papers=hits)


@tool
def analyze_literature(runtime: ToolRuntime, focus: str = "") -> Command:
    """Ask the analyst subagent for themes, contradictions, methodology, trends,
    limitations and gaps across the current paper list."""
    store = _store(runtime)
    if len(P.active_papers(store)) < 3:
        return _reply(runtime, "Too few papers to analyse; research more first.")
    _emit(runtime, agent="analyst", event="started")
    analysis = _impl(runtime, "run_analyst")(_topic(runtime), store, focus).model_dump()
    text = (f"Analysis ready: {len(analysis['themes'])} themes, {len(analysis['contradictions'])} "
            f"contradictions, {len(analysis['gaps'])} gaps.\n\n" + subagents.analysis_to_text(analysis))
    return _reply(runtime, text, analysis=analysis)


@tool
def write_review(instructions: str, runtime: ToolRuntime, exclude_refs: list[str] | None = None) -> Command:
    """Ask the writer subagent for a draft (or a revision, if a critique exists).

    `instructions` should name the structure, emphasis and anything the critic
    asked to fix. A human approves the paper set before the first draft.
    Leave `exclude_refs` empty: the human reviewer fills it in when they untick papers.
    """
    store = _store(runtime)
    dropped: dict[str, dict] = {}
    if exclude_refs:
        by_ref = {p.get("ref"): key for key, p in store.items()}
        dropped = {by_ref[r]: {"excluded": True} for r in exclude_refs if r in by_ref}
        store = {k: ({**p, "excluded": True} if k in dropped else p) for k, p in store.items()}
    if not P.active_papers(store):
        return _reply(runtime, "No papers to write from; research first.", papers=dropped)
    _emit(runtime, agent="writer", event="started")
    result = _impl(runtime, "run_writer")(
        _topic(runtime), store, runtime.state.get("analysis"), instructions,
        previous_draft=runtime.state.get("draft", ""), critique=runtime.state.get("critique"),
    )
    draft, verification = (result, None) if isinstance(result, str) else result
    check = P.check_citations(draft, store)
    text = (f"Draft written: {len(draft.split())} words, cites {len(check['cited'])} papers. "
            + (f"The reviewer excluded {len(dropped)} papers. " if dropped else "")
            + _verification_note(verification)
            + f"Unknown refs: {check['unknown_refs'] or 'none'}. Call critique_review next.")
    return _reply(runtime, text, draft=draft, papers=dropped, verification=verification)


def _verification_note(verification: dict[str, Any] | None) -> str:
    if not verification:
        return ""
    c = verification["counts"]
    return (f"Claim check: {c['supported']} supported, {c['revised']} rewritten from the papers, "
            f"{c['partly'] + c['not_supported']} still not fully supported, "
            f"{verification.get('deleted', 0)} removed. ")


@tool
def critique_review(runtime: ToolRuntime) -> Command:
    """Ask the critic subagent to score the current draft (1-5 rubric) and check
    every citation against the paper list."""
    draft = runtime.state.get("draft")
    if not draft:
        return _reply(runtime, "No draft yet; call write_review first.")
    _emit(runtime, agent="critic", event="started")
    critique = _impl(runtime, "run_critic")(_topic(runtime), _store(runtime), draft)
    scores = ", ".join(f"{k} {critique[k]}" for k in
                       ("coverage", "grounding", "synthesis", "critical_depth", "structure"))
    text = (f"Verdict: {critique['verdict']} (mean {critique['mean_score']}; {scores}).\n"
            "Issues:\n" + "\n".join(f"- {i}" for i in critique["issues"]) +
            ("\nMissing topics:\n" + "\n".join(f"- {m}" for m in critique["missing_topics"])
             if critique["missing_topics"] else ""))
    return _reply(runtime, text, critique=critique)


LEAD_TOOLS = [research, list_papers, drop_papers, analyze_literature, write_review, critique_review]

LEAD_PROMPT = """You lead a small team that writes evidence-based literature reviews.
Your tools call specialist subagents; you decide what to do and in what order.

A good run usually looks like this, but adapt it to the topic:
1. Plan 3-5 focused sub-questions that together cover the topic.
2. Call `research` once per sub-question IN THE SAME TURN so the searches run in parallel.
3. Call `list_papers`; drop papers that are off-topic or clearly weak.
   Aim for roughly 12-25 relevant papers. Research a gap again if coverage is thin.
4. Call `analyze_literature`.
5. Call `write_review` with clear instructions. A human approves the paper set first;
   if they reject, follow their feedback.
6. Call `critique_review`. If the verdict is "revise", call `write_review` again with the
   issues as instructions. If it is "research_more", research the missing topics, then
   analyse and write again. Stop once the verdict is "accept" or you have revised twice.

Only `write_review` writes the review: never write review text, sections or findings
yourself, and never add facts from your own knowledge. If searches keep returning
few relevant papers, stop after two more attempts and call `write_review` with the
papers you have, asking the writer to say which sub-topics have thin coverage.

Finish with a short message for the user: what the review covers, the final scores,
and any limitations (e.g. thin coverage of a sub-topic). The review itself is saved
from state, so do not repeat it."""


# ── Guard: the lead must not write the review itself ─────────────────────

REVIEW_GUARD_NUDGE = """[Automatic check] Your last reply was review text, but the
review must come from `write_review`, which writes only from the paper list and checks
every citation. That reply was discarded. Call `write_review` now with the papers you
have, and ask the writer to note which sub-topics have thin coverage."""

REVIEW_GUARD_NO_PAPERS = """[Automatic check] Your last reply was review text, but there
are no papers to ground it, and the review must come from `write_review`. That reply
was discarded. Call `research` with broader sub-questions, or finish with a short
message saying that too few papers were found."""

REVIEW_GUARD_STOP = ("Stopped without a review: the lead tried to write the review itself instead "
                     "of using the paper list, so the text was discarded. Try a broader topic.")

MAX_REVIEW_GUARD_NUDGES = 1


def looks_like_review(message: AIMessage) -> bool:
    """A final reply that is really a review: long, sectioned, or cut off at the
    output limit. The lead's normal closing message is a short summary."""
    text = message.text or ""
    headings = sum(1 for line in text.splitlines()
                   if line.lstrip().startswith("#") or (line.strip().startswith("**") and line.strip().endswith("**")))
    cut_off = (message.response_metadata or {}).get("finish_reason") in ("length", "max_tokens")
    return len(text.split()) > 250 or headings >= 2 or (cut_off and len(text.split()) > 80)


class LeadWritesReviewGuard(AgentMiddleware):
    """When the lead ends with review text of its own instead of calling
    `write_review`, that text skips the writer, the claim check and the critic,
    and is lost anyway (only the `draft` in state is saved). Discard it and send
    the lead back once with an instruction; if it does it again, end with a clear
    message instead of an ungrounded review."""

    state_schema = ResearchState

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: ResearchState, runtime: Any) -> dict[str, Any] | None:
        last = state["messages"][-1] if state.get("messages") else None
        if not isinstance(last, AIMessage) or last.tool_calls or state.get("draft"):
            return None
        if not looks_like_review(last):
            return None
        nudges = state.get("review_guard_nudges", 0)
        if nudges >= MAX_REVIEW_GUARD_NUDGES:
            return {"messages": [AIMessage(REVIEW_GUARD_STOP, id=last.id)]}
        has_papers = bool(P.active_papers(state.get("papers") or {}))
        return {
            "messages": [
                AIMessage("(Review text discarded: the review must come from write_review.)", id=last.id),
                HumanMessage(REVIEW_GUARD_NUDGE if has_papers else REVIEW_GUARD_NO_PAPERS, name="review_guard"),
            ],
            "review_guard_nudges": nudges + 1,
            "jump_to": "model",
        }


def _needs_approval(request: Any) -> bool:
    return not request.state.get("draft")


def _write_review_description(tool_call: dict, state: dict, runtime: Any) -> str:
    papers = P.active_papers(state.get("papers") or {})
    listing = "\n".join(P.format_paper_line(p) for p in papers)
    return (f"The lead wants to write the review from {len(papers)} papers.\n"
            f"Instructions: {tool_call['args'].get('instructions', '')}\n\nPapers:\n{listing}")


def _context_middleware(s: Settings) -> list:
    """Keep the lead's requests small on providers with tight per-request limits.
    Only the request is edited; the full history stays in state and in the UI."""
    if not s.lead_context_trigger:
        return []
    return [ContextEditingMiddleware(edits=[ClearToolUsesEdit(
        trigger=s.lead_context_trigger,
        keep=2,
        exclude_tools=("write_todos",),
        placeholder="[Older tool result cleared to save space. Call list_papers for the current paper list.]",
    )])]


def build_agent(checkpointer: Any = None, settings: Settings | None = None, model: Any = None):
    """Build the compiled lead agent (a LangGraph graph)."""
    s = settings or get_settings()
    return create_agent(
        model or models.lead_model(s),
        tools=LEAD_TOOLS,
        system_prompt=LEAD_PROMPT,
        state_schema=ResearchState,
        middleware=[
            TodoListMiddleware(),
            HumanInTheLoopMiddleware(interrupt_on={
                "write_review": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": _write_review_description,
                    # Ask once, before the first draft. Revisions after the critique
                    # run without asking again. If the human sends the lead back to
                    # search more, there is still no draft, so it asks again then.
                    "when": _needs_approval,
                },
            }),
            ModelCallLimitMiddleware(run_limit=s.max_lead_model_calls, exit_behavior="end"),
            ToolCallLimitMiddleware(tool_name="research", run_limit=s.max_research_calls),
            ToolCallLimitMiddleware(tool_name="write_review", run_limit=s.max_write_calls),
            ToolRetryMiddleware(tools=["research"], max_retries=1),
            LeadWritesReviewGuard(),
            *_context_middleware(s),
            AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
        ],
        checkpointer=checkpointer,
        name="research_lead",
    )


def _trace_config(mode: str, s: Settings | None = None) -> dict[str, Any]:
    """Stable LangSmith metadata and tags, copied onto every child run, so traces
    can be filtered by mode, provider and model. The agent server adds thread_id."""
    metadata: dict[str, Any] = {"mode": mode}
    if s is not None:
        metadata.update(provider=s.provider, lead_model=s.lead_model)
    return {"metadata": metadata, "tags": [mode]}


def make_graph():
    """Entry point for `langgraph dev` / LangGraph Studio (it supplies its own checkpointer)."""
    s = get_settings()
    return build_agent(settings=s).with_config(_trace_config("live", s))


def make_demo_graph():
    """Same agent and middleware, no model calls: a scripted lead, real database
    searches and template subagents. For trying the UI without a Claude key."""
    from research_agent import demo
    agent = build_agent(model=demo.DemoLeadModel())
    return agent.with_config({"configurable": {"research_backend": "demo"}, **_trace_config("demo")})


def initial_input(topic: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": f"Write a literature review on: {topic}"}],
            "topic": topic, "papers": {}}
