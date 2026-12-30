"""token_report attributes each model call to the lead or the step that made it."""

from types import SimpleNamespace as NS

from evals.token_report import report


def test_groups_calls_by_step_and_model():
    runs = [
        NS(id="root", name="research_lead", run_type="chain", parent_run_ids=[], metadata={}),
        NS(id="w", name="write_review", run_type="tool", parent_run_ids=["root"], metadata={}),
        NS(id="1", name="ChatGroq", run_type="llm", parent_run_ids=["root"], prompt_tokens=100,
           completion_tokens=10, metadata={"ls_model_name": "big"}),
        NS(id="2", name="ChatGroq", run_type="llm", parent_run_ids=["root"], prompt_tokens=200,
           completion_tokens=20, metadata={"ls_model_name": "big"}),
        NS(id="3", name="ChatGroq", run_type="llm", parent_run_ids=["root", "w"], prompt_tokens=50,
           completion_tokens=500, metadata={"ls_model_name": "big"}),
    ]
    assert report(runs) == [("write_review", "big", 1, 50, 500), ("lead", "big", 2, 300, 30)]
