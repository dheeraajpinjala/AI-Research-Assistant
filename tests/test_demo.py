"""The model-free demo lead follows the same approval flow as a live run."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from research_agent import demo, lead, papers as P


def fake_search(question: str):
    words = question.split()[:3]
    found = [P.Paper(title=f"{' '.join(words)} study {i}", authors=["A. Author"], year=2024,
                     abstract=f"A study of {question}.", source="openalex") for i in range(3)]
    return found, f"found {len(found)}", ["openalex"]


def demo_agent(monkeypatch):
    monkeypatch.setattr(demo, "run_search", fake_search)
    agent = lead.build_agent(checkpointer=InMemorySaver(), model=demo.DemoLeadModel())
    return agent, {"configurable": {"thread_id": "demo-t", "research_backend": "demo"}}


def test_more_papers_request_is_read_from_the_ui_message():
    msg = "The reader wants more papers before writing: field studies in Asia. Research this, then call write_review again."
    assert demo.more_papers_request(msg) == "field studies in Asia"
    assert demo.more_papers_request("Stop here; do not write the review.") is None


def test_search_for_more_papers_searches_then_asks_again(monkeypatch):
    agent, cfg = demo_agent(monkeypatch)
    first = agent.invoke(lead.initial_input("coral reef bleaching"), cfg)
    assert first.get("__interrupt__")
    before = len(first["papers"])

    ask = "The reader wants more papers before writing: bleaching recovery after heatwaves. Research this, then call write_review again."
    again = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": ask}]}), cfg)
    assert again.get("__interrupt__"), "should come back for approval, not stop"
    assert len(again["papers"]) > before
    assert not again.get("draft")

    done = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    assert done.get("draft") and done.get("critique")


def test_stop_here_ends_without_a_review(monkeypatch):
    agent, cfg = demo_agent(monkeypatch)
    agent.invoke(lead.initial_input("coral reef bleaching"), cfg)
    done = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "Stop here; do not write the review."}]}), cfg)
    assert not done.get("__interrupt__") and not done.get("draft")
