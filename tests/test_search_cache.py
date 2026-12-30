"""The search cache: the n-th research call for a topic returns the same papers."""

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from research_agent import lead, papers as P, search_cache, subagents
from tests.test_lead import ScriptedModel, call


def _run(topic, questions, thread):
    model = ScriptedModel(messages=iter([
        AIMessage("", tool_calls=[call("research", {"sub_questions": questions}, 1)]),
        AIMessage("ok"), AIMessage("Stopping here.")]))
    agent = lead.build_agent(checkpointer=InMemorySaver(), model=model)
    return agent.invoke(lead.initial_input(topic), {"configurable": {"thread_id": thread}})


def _stub(monkeypatch, calls):
    def search(q):
        calls.append(q)
        return [P.Paper(title=f"Paper on {q} #{len(calls)}", year=2024, source="stub")], "note", ["openalex"]
    monkeypatch.setattr(subagents, "run_search", search)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("SEARCH_CACHE", raising=False)
    calls = []
    _stub(monkeypatch, calls)
    _run("topic", ["a"], "c1"); _run("topic", ["a"], "c2")
    assert calls == ["a", "a"]


def test_rerun_of_a_topic_reuses_the_papers_whatever_the_wording(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_CACHE", "1")
    monkeypatch.setenv("SEARCH_CACHE_DIR", str(tmp_path))
    calls = []
    _stub(monkeypatch, calls)
    first = _run("GNN traffic", ["a", "b"], "c3")
    again = _run("gnn  traffic", ["differently worded"], "c4")
    assert calls == ["a", "b"]
    titles = lambda st: sorted(p["title"] for p in st["papers"].values())
    assert titles(again) == titles(first)
    reply = [m for m in again["messages"] if m.type == "tool"][0].text
    assert "(cached search)" in reply


def test_empty_results_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_CACHE", "1")
    monkeypatch.setenv("SEARCH_CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(subagents, "run_search", lambda q: calls.append(q) or ([], "rate limited", []))
    _run("topic", ["a"], "c5"); _run("topic", ["a"], "c6")
    assert calls == ["a", "a"]
    assert search_cache.load("topic", 0) is None


def test_seed_pins_the_first_call_to_given_papers(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_CACHE", "1")
    monkeypatch.setenv("SEARCH_CACHE_DIR", str(tmp_path))
    paper = P.Paper(title="Seeded", source="openalex", ref="P9", excluded=True, found_by=["old q"])
    search_cache.seed("topic", [paper], "From experiment X.")
    calls = []
    _stub(monkeypatch, calls)
    final = _run("topic", ["anything"], "c7")
    assert not calls
    (only,) = final["papers"].values()
    assert only["title"] == "Seeded" and only["ref"] == "P1" and not only["excluded"]
