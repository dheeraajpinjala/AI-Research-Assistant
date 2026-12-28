"""End-to-end wiring of the lead agent with a scripted model and stubbed subagents.

No API calls: checks parallel research merging into shared state, the
human-approval pause before write_review, resume, and the critique step.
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1),
                                  call("research", {"sub_question": "q2"}, 2)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
        AIMessage("", tool_calls=[call("drop_papers", {"refs": ["P1", "P99"], "reason": "off-topic"}, 2)]),
        AIMessage("ok"),
    ])
    final = agent.invoke(lead.initial_input("topic"), {"configurable": {"thread_id": "t3"}})
    active = [p["ref"] for p in P.active_papers(final["papers"])]
    assert active == ["P2", "P3"]
    assert "Unknown refs: ['P99']" in final["messages"][-2].content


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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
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
        AIMessage("", tool_calls=[call("research", {"sub_question": "q1"}, 1)]),
        AIMessage("", tool_calls=[call("write_review", {"instructions": "x"}, 2)]),
        AIMessage("Done."),
    ])
    config = {"configurable": {"thread_id": "t-ver"}}
    agent.invoke(lead.initial_input("topic"), config)
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert final["draft"] == "Review citing [P1]." and final["verification"] == verification
    note = [m for m in final["messages"] if m.type == "tool" and m.name == "write_review"][0].text
    assert "Claim check: 1 supported" in note
