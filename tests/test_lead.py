"""End-to-end wiring of the lead agent with a scripted model and stubbed subagents.

No API calls: checks parallel research merging into shared state, the
human-approval pause before write_review, resume, the critique step, the
revision it makes by itself, and the plan the tools keep for the UI.
"""

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from research_agent import lead, papers as P, subagents


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def call(name: str, args: dict, i: int) -> dict:
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


@pytest.fixture
def stubs(monkeypatch):
    def fake_search(q):
        base = [P.Paper(title=f"{q} study {n}", year=2024, citations=n, source="stub",
                        abstract="x" * 80) for n in (1, 2)]
        shared = P.Paper(title="Shared foundational paper", doi="10.1/shared", year=2020,
                         citations=500, source="stub")
        return [*base, shared], f"note for {q}", ["openalex"]

    monkeypatch.setattr(subagents, "run_search", fake_search)
    monkeypatch.setattr(subagents, "run_writer",
                        lambda topic, store, analysis, instructions, **kw: "Review citing [P1] and [P2].")
    monkeypatch.setattr(subagents, "run_critic", lambda topic, store, draft: {
        "coverage": 4, "grounding": 5, "synthesis": 4, "critical_depth": 4, "structure": 4,
        "issues": [], "missing_topics": [], "verdict": "accept", "mean_score": 4.2,
        "citation_check": P.check_citations(draft, store)})


def build(script):
    model = ScriptedModel(messages=iter(script))
    return lead.build_agent(checkpointer=InMemorySaver(), model=model)


def test_parallel_research_approval_and_critique(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1", "q2"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "thematic"}, 3)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 4)]),
        AIMessage("Done: review accepted."),
    ])
    config = {"configurable": {"thread_id": "t1"}}
    agent.invoke(lead.initial_input("topic"), config)

    snap = agent.get_state(config)
    assert snap.interrupts, "should pause for approval before write_review"
    request = snap.interrupts[0].value["action_requests"][0]
    assert request["name"] == "write_review" and "5 papers" in request["description"]

    store = snap.values["papers"]
    assert len(store) == 5  # 2 + 2 unique, plus the shared paper merged once
    shared = store["doi:10.1/shared"]
    assert shared["found_by"] == ["q1", "q2"]
    assert sorted(p["ref"] for p in store.values()) == ["P1", "P2", "P3", "P4", "P5"]
    assert "draft" not in snap.values

    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1] and [P2]."
    assert final["critique"]["verdict"] == "accept"
    assert final["messages"][-1].text == "Done: review accepted."


def test_revision_does_not_ask_again(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "first"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "fix issues"}, 4)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-rev"}}
    agent.invoke(lead.initial_input("topic"), config)
    assert agent.get_state(config).interrupts, "first draft needs approval"
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert not agent.get_state(config).interrupts, "the revision must not ask again"
    writes = [m for m in final["messages"] if m.type == "tool" and m.name == "write_review"]
    assert len(writes) == 2
    assert final["messages"][-1].text == "Done."


def test_unticked_papers_excluded_in_one_approval(stubs, monkeypatch):
    seen = {}
    def writer(topic, store, analysis, instructions, **kw):
        seen["active"] = sorted(p["ref"] for p in P.active_papers(store))
        seen["instructions"] = instructions
        return "Review citing [P2]."
    monkeypatch.setattr(subagents, "run_writer", writer)
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "lead's plan"}, 2)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-edit"}}
    agent.invoke(lead.initial_input("topic"), config)
    edit = {"type": "edit", "edited_action": {"name": "write_review",
            "args": {"instructions": "focus on deployment", "exclude_refs": ["P1"]}}}
    final = agent.invoke(Command(resume={"decisions": [edit]}), config)
    assert seen == {"active": ["P2", "P3"], "instructions": "focus on deployment"}
    excluded = [p["ref"] for p in final["papers"].values() if p.get("excluded")]
    assert excluded == ["P1"]
    assert not agent.get_state(config).interrupts


def test_reject_skips_writer(stubs, monkeypatch):
    called = []
    monkeypatch.setattr(subagents, "run_writer", lambda *a, **k: called.append(1) or "x")
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "go"}, 2)]),
        AIMessage("Understood, stopping."),
    ])
    config = {"configurable": {"thread_id": "t2"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "add more papers"}]}), config)
    assert not called
    tool_msgs = [m for m in final["messages"] if m.type == "tool" and m.name == "write_review"]
    assert tool_msgs and "add more papers" in str(tool_msgs[-1].content)


def test_drop_papers_excludes_from_active(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("drop_papers", {"refs": ["P1", "P99"], "reason": "off-topic"}, 2)]),
        AIMessage("ok"),
        AIMessage("Stopping here."),  # answers the guard's nudge to call write_review
    ])
    final = agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t3"}})
    active = [p["ref"] for p in P.active_papers(final["papers"])]
    assert active == ["P2", "P3"]
    drop_reply = [m for m in final["messages"] if m.type == "tool" and m.name == "drop_papers"][0]
    assert "Unknown refs: ['P99']" in drop_reply.content


def test_search_subagent_collects_and_ranks(monkeypatch):
    from research_agent import sources

    def fake_openalex(query, limit):
        return [P.Paper(title="Protein folding with transformers", citations=50, source="OpenAlex"),
                P.Paper(title="Unrelated cooking paper", citations=900, source="OpenAlex")]

    def broken(query, limit):
        raise RuntimeError("boom")

    monkeypatch.setitem(sources.SOURCES, "openalex", fake_openalex)
    monkeypatch.setitem(sources.SOURCES, "arxiv", broken)
    model = ScriptedModel(messages=iter([
        AIMessage("", tool_calls=[call("openalex", {"query": "protein folding transformers"}, 1),
                                  call("arxiv", {"query": "protein folding transformers"}, 2)]),
        AIMessage("Found good coverage on OpenAlex; arXiv failed."),
    ]))
    agent = subagents.build_search_agent(model=model)
    found, summary, used = subagents.run_search("transformers for protein folding", agent=agent)
    assert found[0].title == "Protein folding with transformers"
    assert "arXiv failed" in summary
    assert used == ["arxiv", "openalex"]


SELF_WRITTEN = "# My review\n\n## Background\n\n" + "AlphaFold changed everything. " * 120


def test_lead_writing_review_itself_is_sent_back_to_writer(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage(SELF_WRITTEN),                                                    # the lead improvises
        AIMessage("", tool_calls=[call("write_review", {"instructions": "use what we have"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-guard"}}
    agent.invoke(lead.initial_input("topic"), config)
    snap = agent.get_state(config)
    assert snap.interrupts and snap.interrupts[0].value["action_requests"][0]["name"] == "write_review"
    texts = [m.text for m in snap.values["messages"]]
    assert not any("AlphaFold changed everything" in t for t in texts), "improvised review is discarded"
    nudges = [m for m in snap.values["messages"] if m.type == "human" and m.name == "review_guard"]
    assert len(nudges) == 1 and "write_review" in nudges[0].text

    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1] and [P2]."
    assert final["messages"][-1].text == "Done."


def test_lead_writing_review_twice_stops_cleanly(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage(SELF_WRITTEN),
        AIMessage(SELF_WRITTEN),                                                    # ignores the nudge
    ])
    final = agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t-guard2"}})
    assert "draft" not in final
    assert final["messages"][-1].text == lead.REVIEW_GUARD_STOP
    assert not any("AlphaFold changed everything" in m.text for m in final["messages"])


def test_short_closing_message_is_not_mistaken_for_a_review():
    assert not lead.looks_like_review(AIMessage("Done: the review covers 3 themes; accepted at 4.2."))
    assert lead.looks_like_review(AIMessage(SELF_WRITTEN))
    cut = AIMessage("**Literature Review**\n\n" + "word " * 100, response_metadata={"finish_reason": "length"})
    assert lead.looks_like_review(cut)


def test_verification_is_saved_with_the_draft(stubs, monkeypatch):
    verification = {"sentences": [{"text": "x [P1]", "refs": ["P1"], "status": "supported", "reason": ""}],
                    "counts": {"supported": 1, "revised": 0, "partly": 0, "not_supported": 0, "unchecked": 0},
                    "deleted": 0}
    monkeypatch.setattr(subagents, "run_writer", lambda *a, **k: ("Review citing [P1].", verification))
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-ver"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1]." and final["verification"] == verification
    note = [m for m in final["messages"] if m.type == "tool" and m.name == "write_review"][0].text
    assert "Claim check: 1 supported" in note


def test_research_reply_lists_refs_matching_state(stubs):
    agent = build([AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1", "q2"]}, 1)]),
                   AIMessage("ok"), AIMessage("Stopping here.")])
    final = agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t-refs"}})
    reply = [m for m in final["messages"] if m.type == "tool"][0].text
    for p in final["papers"].values():
        assert f"[{p['ref']}] {p['title']}" in reply
    assert "Paper list (5 papers)" in reply


def test_plan_is_kept_by_the_tools(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-plan"}}
    agent.invoke(lead.initial_input("topic"), config)
    todos = agent.get_state(config).values["todos"]
    assert [t["status"] for t in todos] == ["completed", "in_progress", "pending", "pending", "pending"]
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert all(t["status"] == "completed" for t in final["todos"])


def _rubric(verdict, issues=()):
    return {"coverage": 3, "grounding": 4, "synthesis": 2, "critical_depth": 2, "structure": 3,
            "issues": list(issues), "missing_topics": [], "verdict": verdict,
            "mean_score": 2.8 if verdict == "revise" else 4.0, "citation_check": {}}


def test_revise_verdict_revises_once_inside_the_critique(stubs, monkeypatch):
    drafts = iter(["First draft [P1].", "Revised draft [P1] [P2]."])
    seen = []
    def writer(topic, store, analysis, instructions, previous_draft="", critique=None):
        seen.append((instructions, previous_draft))
        return next(drafts)
    verdicts = iter([_rubric("revise", ["Compare methods directly"]), _rubric("accept")])
    monkeypatch.setattr(subagents, "run_writer", writer)
    monkeypatch.setattr(subagents, "run_critic", lambda topic, store, draft: next(verdicts))
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-auto"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Revised draft [P1] [P2]."
    assert final["critique"]["verdict"] == "accept" and final["auto_revisions"] == 1
    assert "Compare methods directly" in seen[1][0] and seen[1][1] == "First draft [P1]."
    note = [m for m in final["messages"] if m.type == "tool" and m.name == "critique_review"][0].text
    assert "Revised once from the critique" in note
    assert not agent.get_state(config).interrupts


def test_second_revise_verdict_does_not_loop(stubs, monkeypatch):
    writes = []
    monkeypatch.setattr(subagents, "run_writer", lambda *a, **k: writes.append(1) or "Draft [P1].")
    monkeypatch.setattr(subagents, "run_critic", lambda topic, store, draft: _rubric("revise", ["x"]))
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-loop"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert len(writes) == 2  # the first draft and one automatic revision, no more
    note = [m for m in final["messages"] if m.type == "tool" and m.name == "critique_review"][0].text
    assert "already revised once" in note


def test_parallel_searches_keep_the_callers_context(stubs, monkeypatch):
    import contextvars
    marker = contextvars.ContextVar("marker", default="lost")
    seen = []
    def search(q):
        seen.append(marker.get())
        return [P.Paper(title=f"{q} paper", year=2024, source="stub")], "note", ["openalex"]
    monkeypatch.setattr(subagents, "run_search", search)
    marker.set("kept")
    agent = build([AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1", "q2", "q3"]}, 1)]),
                   AIMessage("ok"), AIMessage("Stopping here.")])
    agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t-ctx"}})
    assert seen == ["kept"] * 3


def test_failed_critique_keeps_the_draft(stubs, monkeypatch):
    def broken(*a, **k):
        raise ValueError("cut off")
    monkeypatch.setattr(subagents, "run_critic", broken)
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done, not scored."),
    ])
    config = {"configurable": {"thread_id": "t-crit-fail"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1] and [P2]." and "critique" not in final
    note = [m for m in final["messages"] if m.type == "tool" and m.name == "critique_review"][0].text
    assert "could not score" in note
    assert all(t["status"] == "completed" for t in final["todos"])


def test_lead_announcing_instead_of_calling_writer_is_nudged(stubs):
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("**Next step:** I'll hand the papers to the writer. Please approve the list."),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "thematic"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-announce"}}
    agent.invoke(lead.initial_input("topic"), config)
    snap = agent.get_state(config)
    assert snap.interrupts, "the nudge leads to write_review and its approval pause"
    nudges = [m for m in snap.values["messages"] if m.type == "human" and m.name == "review_guard"]
    assert len(nudges) == 1 and "write_review" in nudges[0].text
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1] and [P2]."


def test_no_nudge_without_papers(stubs, monkeypatch):
    monkeypatch.setattr(subagents, "run_search", lambda q: ([], "nothing found", []))
    agent = build([
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("Too few papers were found for this topic."),
    ])
    final = agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t-nopapers"}})
    assert final["messages"][-1].text == "Too few papers were found for this topic."
    assert not final.get("review_guard_nudges")


def test_daily_limit_stops_new_reviews_but_not_resumes(stubs):
    script = [
        AIMessage("", tool_calls=[call("research", {"sub_questions": ["q1"]}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("", tool_calls=[call("critique_review", {}, 3)]),
        AIMessage("Done."),
    ]
    agent = lead.build_agent(checkpointer=InMemorySaver(), model=ScriptedModel(messages=iter(script)), daily_limit=1)

    first = {"configurable": {"thread_id": "t-limit-1"}}
    paused = agent.invoke(lead.initial_input("topic"), first)
    assert paused.get("__interrupt__")  # the one allowed review reaches the approval step
    second = agent.invoke(lead.initial_input("other topic"), {"configurable": {"thread_id": "t-limit-2"}})
    assert second["notice"] == lead.DAILY_LIMIT_NOTICE and not second.get("papers")
    # Approving the first review is not a new review, so it still finishes.
    done = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), first)
    assert done.get("draft")
