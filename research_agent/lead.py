"""The Research Lead: an Opus agent that calls specialist subagents as tools.

This is LangChain's "subagents" multi-agent pattern (the replacement for
`langgraph-supervisor`). The lead decides what to do next; nothing about the
order is hard-coded. Guard rails come from middleware:

- (no TodoListMiddleware)       the plan shown in the UI is kept by the tools
                                themselves, which saves the lead two model calls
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

import contextvars
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
    hook_config,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langgraph.types import Command

from research_agent import models, papers as P, relevance, search_cache, subagents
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
    # The plan the UI shows. Written by the tools from what has been done, not by
    # the lead, so it costs no model calls.
    todos: NotRequired[list[dict[str, str]]]
    # Revisions the critique step made by itself after a "revise" verdict.
    auto_revisions: NotRequired[int]
    # A message for the reader when the server declined to start the review.
    notice: NotRequired[str]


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


PLAN_STEPS = [
    ("research", "Search the literature (sub-questions in parallel)"),
    ("papers", "Check the paper list"),
    ("analysis", "Analyse themes, contradictions and gaps"),
    ("draft", "Write the review (after your approval)"),
    ("critique", "Critique, revise if needed, and finish"),
]


def plan_todos(done: set[str]) -> list[dict[str, str]]:
    """The fixed plan with each step's status: the first step not done is in progress."""
    todos, current = [], False
    for key, content in PLAN_STEPS:
        if key in done:
            status = "completed"
        elif not current:
            status, current = "in_progress", True
        else:
            status = "pending"
        todos.append({"content": content, "status": status})
    return todos


def _done_steps(state: dict[str, Any], *also: str) -> set[str]:
    done = set(also)
    if state.get("papers"):
        done.add("research")
    for key in ("analysis", "draft", "critique"):
        if state.get(key):
            done.add(key)
    # A later step done means the earlier ones are behind us, even if one was skipped.
    order = [key for key, _ in PLAN_STEPS]
    last = max((order.index(k) for k in done if k in order), default=-1)
    return done | set(order[:last + 1])


def _reply(runtime: ToolRuntime, text: str, *, step: str | None = None, **updates: Any) -> Command:
    """A tool result, plus the plan updated for what this tool just did."""
    if step is not None:
        state = {**(runtime.state or {}), **{k: v for k, v in updates.items() if v}}
        updates["todos"] = plan_todos(_done_steps(state, step))
    return Command(update={**updates, "messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)]})


# ── Lead tools ────────────────────────────────────────────────────────────

MAX_SUB_QUESTIONS = 5


def _paper_listing(store: dict[str, dict[str, Any]]) -> str:
    active = P.active_papers(store)
    if not active:
        return "No papers collected yet."
    lines = [P.format_paper_line(p) + f" Relevance {p.get('relevance', 0):.2f}." for p in active]
    dropped = len(store) - len(active)
    return "\n".join(lines) + (f"\n({dropped} papers excluded)" if dropped else "")


@tool
def research(sub_questions: list[str], runtime: ToolRuntime) -> Command:
    """Send search subagents to find papers, one per focused sub-question (3-5 of
    them), all in this one call; they run in parallel. Papers found are added to
    the shared paper list, and the reply lists every paper with its ref (P1, P2, ...).
    """
    questions = [q.strip() for q in sub_questions if q and q.strip()][:MAX_SUB_QUESTIONS]
    if not questions:
        return _reply(runtime, "Give at least one sub-question.")
    run_search = _impl(runtime, "run_search")

    def one(question: str):
        _emit(runtime, agent="search", event="started", question=question)
        found, summary, sources = run_search(question)
        _emit(runtime, agent="search", event="finished", question=question, kept=len(found), sources=sources)
        return question, found, summary, sources

    call_index = sum(1 for m in runtime.state.get("messages", [])
                     if isinstance(m, ToolMessage) and m.name == "research")
    results = search_cache.load(_topic(runtime), call_index)
    if results is None:
        workers = max(1, min(len(questions), get_settings().search_concurrency))
        relevance.review_topic.set(_topic(runtime))  # each search judges papers against the topic
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Copy this thread's context for each task (here, not inside the worker), so
            # each search keeps the LangGraph stream writer and its LangSmith parent run.
            futures = [pool.submit(contextvars.copy_context().run, one, q) for q in questions]
            results = [f.result() for f in futures]
        search_cache.save(_topic(runtime), call_index, results)

    batch: dict[str, dict[str, Any]] = {}
    notes = []
    for question, found, summary, sources in results:
        for paper in found:
            key = P.paper_key(paper)
            entry = batch.get(key) or paper.model_dump(exclude={"ref"})
            entry["found_by"] = sorted(set(entry.get("found_by") or []) | {question})
            batch[key] = entry
        notes.append(f"- '{question}': {len(found)} papers from {', '.join(sources) or 'no databases'}. {summary}")
    # The same reducer the graph applies, so these refs match the state's.
    merged = P.merge_papers(_store(runtime), batch)
    text = ("Searches:\n" + "\n".join(notes) + f"\n\nPaper list ({len(P.active_papers(merged))} papers):\n"
            + _paper_listing(merged))
    return _reply(runtime, text, step="research", papers=batch)


@tool
def list_papers(runtime: ToolRuntime) -> str:
    """List the papers collected so far, with their refs (P1, P2, ...)."""
    return _paper_listing(_store(runtime))


@tool
def drop_papers(refs: list[str], reason: str, runtime: ToolRuntime) -> Command:
    """Exclude off-topic or low-quality papers by ref, e.g. ["P4", "P9"]."""
    store = _store(runtime)
    by_ref = {p.get("ref"): key for key, p in store.items()}
    hits = {by_ref[r]: {"excluded": True} for r in refs if r in by_ref}
    missing = [r for r in refs if r not in by_ref]
    text = f"Excluded {len(hits)} papers ({reason})." + (f" Unknown refs: {missing}" if missing else "")
    return _reply(runtime, text, step="papers", papers=hits)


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
    return _reply(runtime, text, step="analysis", analysis=analysis)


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
    draft, verification, check = _run_writer(runtime, store, instructions, runtime.state.get("draft", ""),
                                             runtime.state.get("critique"))
    text = (f"Draft written: {len(draft.split())} words, cites {len(check['cited'])} papers. "
            + (f"The reviewer excluded {len(dropped)} papers. " if dropped else "")
            + _verification_note(verification)
            + f"Unknown refs: {check['unknown_refs'] or 'none'}. Call critique_review next.")
    return _reply(runtime, text, step="draft", draft=draft, papers=dropped, verification=verification)


def _run_writer(runtime: ToolRuntime, store: dict[str, dict[str, Any]], instructions: str,
                previous_draft: str, critique: dict[str, Any] | None):
    _emit(runtime, agent="writer", event="started")
    result = _impl(runtime, "run_writer")(_topic(runtime), store, runtime.state.get("analysis"), instructions,
                                          previous_draft=previous_draft, critique=critique)
    draft, verification = (result, None) if isinstance(result, str) else result
    return draft, verification, P.check_citations(draft, store)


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
    store = _store(runtime)
    _emit(runtime, agent="critic", event="started")
    try:
        critique = _impl(runtime, "run_critic")(_topic(runtime), store, draft)
    except Exception as e:  # noqa: BLE001 - a failed critique must not lose the review
        return _reply(runtime, f"The critic could not score this draft ({type(e).__name__}); the draft "
                      "stands as written. Finish, and mention that it was not scored.", step="critique")
    updates: dict[str, Any] = {"critique": critique}
    revised = runtime.state.get("auto_revisions", 0)
    note = ""
    if critique["verdict"] == "revise" and revised < get_settings().auto_revisions:
        # Revise here rather than handing back to the lead: the lead would only
        # pass the issues on, and every lead turn resends its whole context.
        first = critique
        draft, verification, check = _run_writer(runtime, store, revision_instructions(critique), draft, critique)
        _emit(runtime, agent="critic", event="started")
        try:
            critique = _impl(runtime, "run_critic")(_topic(runtime), store, draft)
        except Exception:  # noqa: BLE001 - keep the revision; report the first draft's scores
            critique = {**first, "rescored": False}
        updates.update(draft=draft, verification=verification, critique=critique, auto_revisions=revised + 1)
        note = (f"First draft: {first['verdict']} (mean {first['mean_score']}). Revised once from the critique: "
                f"{len(draft.split())} words, cites {len(check['cited'])} papers. "
                + _verification_note(verification)
                + ("Scores for the revision:\n" if critique.get("rescored", True)
                   else "The revision could not be scored; these are the first draft's scores:\n"))
    text = note + _critique_text(critique)
    if critique["verdict"] == "revise":
        text += "\nThe review was already revised once; finish unless an issue is serious."
    return _reply(runtime, text, step="critique", **updates)


def revision_instructions(critique: dict[str, Any]) -> str:
    issues = "\n".join(f"- {i}" for i in critique.get("issues") or []) or "- Improve synthesis and depth."
    return ("Revise the draft to fix the critic's issues. Keep what works; change only what the "
            f"issues need, using only the paper list.\nIssues:\n{issues}")


def _critique_text(critique: dict[str, Any]) -> str:
    scores = ", ".join(f"{k} {critique[k]}" for k in
                       ("coverage", "grounding", "synthesis", "critical_depth", "structure"))
    return (f"Verdict: {critique['verdict']} (mean {critique['mean_score']}; {scores}).\n"
            "Issues:\n" + "\n".join(f"- {i}" for i in critique["issues"]) +
            ("\nMissing topics:\n" + "\n".join(f"- {m}" for m in critique["missing_topics"])
             if critique["missing_topics"] else ""))


LEAD_TOOLS = [research, list_papers, drop_papers, analyze_literature, write_review, critique_review]

LEAD_PROMPT = """You lead a small team that writes evidence-based literature reviews.
Your tools call specialist subagents; you decide what to do and in what order.

A good run usually looks like this, but adapt it to the topic:
1. Call `research` ONCE with 3-5 focused sub-questions that together cover the topic;
   they run in parallel and the reply lists every paper with its ref.
2. Drop papers that are off-topic or clearly weak with `drop_papers` (skip this if all
   are relevant). Aim for roughly 12-25 relevant papers; research a gap again only if
   coverage is clearly thin.
3. Call `analyze_literature`.
4. Call `write_review` with clear instructions. Calling it pauses the run for the human
   to approve the paper set, so never ask for approval in a message: just call it.
   If they reject, follow their feedback.
5. Call `critique_review`. On a "revise" verdict it revises the review once by itself
   and scores the revision. If the verdict is "research_more", research the missing
   topics, then analyse and write again. Otherwise finish.

Every turn costs a model call, so combine steps where you can and don't call a tool
just to look at something the last reply already showed.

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

REVIEW_GUARD_NOT_CALLED = """[Automatic check] You ended without calling `write_review`,
so no review exists yet. Call `write_review` now with your instructions for the writer.
The human approval happens automatically when you call it; don't ask for it in a message."""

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
        nudges = state.get("review_guard_nudges", 0)
        has_papers = bool(P.active_papers(state.get("papers") or {}))
        if not looks_like_review(last):
            # Ending with papers but no draft: usually it announced the next step, or
            # asked for approval in text, instead of calling write_review.
            # Stopping is fine when the human said not to write; not when they asked for more papers.
            rejected = any(isinstance(m, ToolMessage) and m.name == "write_review" and m.status == "error"
                           and "wants more papers" not in str(m.content) for m in state["messages"])
            if has_papers and not rejected and nudges < MAX_REVIEW_GUARD_NUDGES:
                return {"messages": [HumanMessage(REVIEW_GUARD_NOT_CALLED, name="review_guard")],
                        "review_guard_nudges": nudges + 1, "jump_to": "model"}
            return None
        if nudges >= MAX_REVIEW_GUARD_NUDGES:
            return {"messages": [AIMessage(REVIEW_GUARD_STOP, id=last.id)]}
        return {
            "messages": [
                AIMessage("(Review text discarded: the review must come from write_review.)", id=last.id),
                HumanMessage(REVIEW_GUARD_NUDGE if has_papers else REVIEW_GUARD_NO_PAPERS, name="review_guard"),
            ],
            "review_guard_nudges": nudges + 1,
            "jump_to": "model",
        }


DAILY_LIMIT_NOTICE = ("Today's free Live reviews have all been used. Live reviews run on a free model "
                      "quota; try again tomorrow, or start a Demo review, which is unlimited.")


class DailyReviewLimit(AgentMiddleware):
    """Stop new Live reviews once `limit` have started today (UTC), so a public demo
    on a free model quota stays usable. Resuming a review (the approval step) is not
    a new review and always goes through."""

    state_schema = ResearchState

    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit
        self._lock = threading.Lock()
        self._day = ""
        self._count = 0

    def _take(self) -> bool:
        today = datetime.now(timezone.utc).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: ResearchState, runtime: Any) -> dict[str, Any] | None:
        if any(isinstance(m, AIMessage) for m in state.get("messages", [])):
            return None  # an existing review carrying on
        if self._take():
            return None
        return {"messages": [AIMessage(DAILY_LIMIT_NOTICE)], "notice": DAILY_LIMIT_NOTICE, "jump_to": "end"}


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
        placeholder="[Older tool result cleared to save space. Call list_papers for the current paper list.]",
    )])]


def build_agent(checkpointer: Any = None, settings: Settings | None = None, model: Any = None,
                daily_limit: int = 0):
    """Build the compiled lead agent (a LangGraph graph). `daily_limit` caps new
    reviews per day; the live server graph passes LIVE_REVIEWS_PER_DAY."""
    s = settings or get_settings()
    return create_agent(
        model or models.lead_model(s),
        tools=LEAD_TOOLS,
        system_prompt=LEAD_PROMPT,
        state_schema=ResearchState,
        middleware=[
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
            *([DailyReviewLimit(daily_limit)] if daily_limit else []),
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
    return build_agent(settings=s, daily_limit=s.live_reviews_per_day).with_config(_trace_config("live", s))


def make_demo_graph():
    """Same agent and middleware, no model calls: a scripted lead, real database
    searches and template subagents. For trying the UI without a Claude key."""
    from research_agent import demo
    agent = build_agent(model=demo.DemoLeadModel())
    return agent.with_config({"configurable": {"research_backend": "demo"}, **_trace_config("demo")})


def initial_input(topic: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": f"Write a literature review on: {topic}"}],
            "topic": topic, "papers": {}}
