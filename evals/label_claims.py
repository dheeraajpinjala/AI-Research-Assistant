"""Check the claim judge against a person: build a LangSmith annotation queue.

    python -m evals.label_claims groq-baseline-aa216cd7      # one or more experiment names

For every cited sentence in the experiments' reviews, this runs the claim judge
(JUDGE_MODEL) and records one run per sentence in the `claim-labels` project:
the sentence, the papers it cites (exactly what the judge saw) and the judge's
verdict. The runs go into the `claim-check-labels` annotation queue, where you
mark each sentence supported, partly or not supported without seeing the judge's
answer first if you keep the output panel closed.

Then `python -m evals.judge_agreement` compares your labels with the judge.
Sentences already in the project are skipped, so it is safe to run again.
"""

from __future__ import annotations

import argparse
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from langsmith import Client
from langsmith.schemas import AnnotationQueueRubricItem, FeedbackCategory, FeedbackConfig

from research_agent import grounding as G, models
from research_agent.config import get_settings

PROJECT = "claim-labels"
QUEUE = "claim-check-labels"
FEEDBACK_KEY = "human_verdict"
VERDICT_SCORE = {"supported": 1.0, "partly": 0.5, "not_supported": 0.0}

RUBRIC = """Read the sentence and the papers it cites (title, authors, year, venue, abstract).
Judge only from what is shown, not from what you know about the field.

- supported: the cited papers state this (paraphrase is fine).
- partly: the idea is there, but the sentence adds detail, numbers, certainty or scope
  the papers don't give.
- not supported: the cited papers don't say this, or say something different.

Keep the run's output closed until you have chosen, so the judge's answer doesn't sway you."""


def ensure_queue(client: Client) -> Any:
    existing = next(iter(client.list_annotation_queues(name=QUEUE)), None)
    if existing:
        return existing
    try:
        client.create_feedback_config(FEEDBACK_KEY, feedback_config=FeedbackConfig(
            type="categorical", categories=[
                FeedbackCategory(value=VERDICT_SCORE["supported"], label="supported"),
                FeedbackCategory(value=VERDICT_SCORE["partly"], label="partly"),
                FeedbackCategory(value=VERDICT_SCORE["not_supported"], label="not supported"),
            ]))
    except Exception:  # noqa: BLE001 - it already exists from an earlier run
        pass
    return client.create_annotation_queue(
        name=QUEUE,
        description="Cited sentences from research reviews, to check the claim judge against a person.",
        rubric_instructions=RUBRIC,
        rubric_items=[AnnotationQueueRubricItem(
            feedback_key=FEEDBACK_KEY, is_required=True,
            description="Is the sentence backed by the papers it cites?")],
    )


def already_labelled(client: Client) -> set[str]:
    if not client.has_project(PROJECT):
        return set()
    return {(r.extra or {}).get("metadata", {}).get("claim_key")
            for r in client.list_runs(project_name=PROJECT, is_root=True)}


def reviews(client: Client, experiment: str) -> list[tuple[str, str, dict[str, Any]]]:
    """(review run id, review text, paper store) for each run in an experiment."""
    project = client.read_project(project_name=experiment)
    out = []
    for run in client.list_runs(project_id=project.id, is_root=True):
        o = run.outputs or {}
        if o.get("review") and o.get("store"):
            out.append((str(run.id), o["review"], o["store"]))
    return out


def queue_missing(client: Client, queue_id: Any, expected: int, timeout: float = 90) -> int:
    """Add every recorded sentence that isn't in the queue yet. Runs become
    queryable a few seconds after they are sent, so wait for all of them."""
    deadline = time.monotonic() + timeout
    while True:
        runs = list(client.list_runs(project_name=PROJECT, is_root=True))
        if len(runs) >= expected or time.monotonic() > deadline:
            break
        time.sleep(3)
    in_queue = {str(r.id) for r in client.list_runs_from_annotation_queue(queue_id)}
    missing = [str(r.id) for r in runs if str(r.id) not in in_queue]
    for i in range(0, len(missing), 50):
        client.add_runs_to_annotation_queue(queue_id, run_ids=missing[i:i + 50])
    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="+", help="LangSmith experiment names whose reviews to label")
    args = parser.parse_args()

    client = Client()
    s = get_settings()
    queue = ensure_queue(client)
    done = already_labelled(client)
    added: list[str] = []

    for experiment in args.experiments:
        for review_id, review, store in reviews(client, experiment):
            by_ref = G.papers_by_ref(store)
            claims = [c for c in G.extract_claims(review) if G.checkable(c, by_ref)]
            claims = [c for c in claims if f"{review_id}:{c.id}" not in done]
            if not claims:
                continue
            verdicts = G.check_claims(claims, by_ref, models.judge_model(s), s)
            for c in claims:
                v = verdicts.get(c.id)
                run_id = str(uuid.uuid4())
                now = datetime.now(timezone.utc)
                client.create_run(
                    name="claim_check", run_type="chain", project_name=PROJECT, id=run_id,
                    inputs={"sentence": c.text, "cited": ", ".join(c.refs),
                            "papers": G.paper_lines(c.refs, by_ref, s)},
                    outputs={"judge_verdict": v.verdict if v else "skipped", "judge_reason": v.reason if v else ""},
                    start_time=now, end_time=now,
                    extra={"metadata": {"claim_key": f"{review_id}:{c.id}", "experiment": experiment,
                                        "judge_model": s.judge_model, "numbers": c.numbers}},
                )
                added.append(run_id)

    if hasattr(client, "flush"):
        client.flush()
    queued = queue_missing(client, queue.id, expected=len(done) + len(added))
    print(f"Recorded {len(added)} new sentences; queued {queued} "
          f"({len(done)} were recorded before).")
    print("Label them in LangSmith: Annotation Queues -> claim-check-labels. "
          "Then run: python -m evals.judge_agreement")


if __name__ == "__main__":
    main()
