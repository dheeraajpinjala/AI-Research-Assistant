"""Check the claim judge against a person: build a LangSmith annotation queue.

    python -m evals.label_claims groq-baseline-aa216cd7      # one or more experiment names

For every cited sentence in the experiments' reviews, this runs the claim judge
(JUDGE_MODEL) and records one run per sentence in the `claim-labels` project:
the sentence, the papers it cites (exactly what the judge saw) and the judge's
verdict. The runs go into the `claim-check-labels` annotation queue, where you
mark each sentence supported, partly or not supported without seeing the judge's
answer first if you keep the output panel closed.

Each item also carries a "where_to_look" hint, made by code rather than a model:
for each cited paper, the abstract sentence that shares the most words with the
claim, and where each number in the claim appears. It never shows the verdict.

    python -m evals.label_claims --add-hints               # add hints to items recorded earlier

Then `python -m evals.judge_agreement` compares your labels with the judge.
Sentences already in the project are skipped, so it is safe to run again.
"""

from __future__ import annotations

import argparse
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from langsmith import Client
from langsmith.schemas import AnnotationQueueRubricItem, FeedbackCategory, FeedbackConfig

from research_agent import grounding as G, models
from research_agent import papers as P
from evals.ls_runs import metadata, root_runs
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

"where_to_look" points to the abstract sentence that shares the most words with the
claim. It is a reading aid found by word overlap, not an answer: the support may be
elsewhere, and shared words don't mean the paper says the same thing.

Keep the run's output closed until you have chosen, so the judge's answer doesn't sway you."""

_PAPER_RE = re.compile(r"^\[(P\d+)\]")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
MIN_SHARED_WORDS = 2


def paper_blocks(papers: str) -> dict[str, list[str]]:
    """{ref: its lines} from paper lines as G.paper_lines writes them."""
    out: dict[str, list[str]] = {}
    ref = None
    for line in papers.splitlines():
        if m := _PAPER_RE.match(line):
            ref = m.group(1)
            out[ref] = []
        if ref:
            out[ref].append(line.strip())
    return out


def abstracts_from_lines(papers: str) -> dict[str, str]:
    """{ref: abstract} from paper lines as G.paper_lines writes them."""
    return {ref: line[len("Abstract:"):].strip() for ref, lines in paper_blocks(papers).items()
            for line in lines if line.startswith("Abstract:")}


def closest_passage(claim: str, abstract: str) -> tuple[str, list[str]] | None:
    """The abstract sentence sharing the most content words with the claim, and those words."""
    words = P._terms(P.CITATION_RE.sub(" ", claim))
    best: tuple[str, list[str]] | None = None
    for sentence in _SENTENCE_END_RE.split(abstract):
        shared = sorted(words & P._terms(sentence))
        if len(shared) >= MIN_SHARED_WORDS and (best is None or len(shared) > len(best[1])):
            best = (sentence.strip(), shared)
    return best


def where_to_look(claim: str, refs: list[str], papers: str) -> str:
    """A reading hint for one sentence. Code only: it never sees the judge's verdict."""
    blocks = paper_blocks(papers)
    abstracts = abstracts_from_lines(papers)
    lines = []
    for ref in refs:
        abstract = abstracts.get(ref)
        if not abstract:
            lines.append(f"{ref}: no abstract, so only the title, authors and venue can back this.")
            continue
        found = closest_passage(claim, abstract)
        lines.append(f'{ref}: closest passage "{found[0]}" (shared words: {", ".join(found[1][:6])})' if found
                     else f"{ref}: no sentence in the abstract shares much wording with the claim.")
    numbers = G.extract_numbers(claim)
    if numbers:
        where = []
        for n in numbers:
            hits = [r for r in refs if G.number_in(n, " ".join(blocks.get(r, [])))]
            where.append(f"{n} (in {', '.join(hits)})" if hits else f"{n} (not in the cited papers' text)")
        lines.append("Numbers to check: " + "; ".join(where))
    lines.append("Found by word overlap, not by the judge: the support may be elsewhere.")
    return "\n".join(lines)


def item_inputs(sentence: str, refs: list[str], papers: str) -> dict[str, str]:
    return {"sentence": sentence, "cited": ", ".join(refs),
            "where_to_look": where_to_look(sentence, refs, papers), "papers": papers}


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
    return {metadata(r).get("claim_key") for r in root_runs(client, PROJECT, ["ID", "METADATA", "EXTRA"])}


def reviews(client: Client, experiment: str) -> list[tuple[str, str, dict[str, Any]]]:
    """(review run id, review text, paper store) for each run in an experiment."""
    out = []
    for run in root_runs(client, experiment, ["ID", "OUTPUTS"]):
        o = run.outputs or {}
        if o.get("review") and o.get("store"):
            out.append((str(run.id), o["review"], o["store"]))
    return out


def queue_missing(client: Client, queue_id: Any, expected: int, timeout: float = 90) -> int:
    """Add every recorded sentence that isn't in the queue yet. Runs become
    queryable a few seconds after they are sent, so wait for all of them."""
    deadline = time.monotonic() + timeout
    while True:
        runs = root_runs(client, PROJECT, ["ID"])
        if len(runs) >= expected or time.monotonic() > deadline:
            break
        time.sleep(3)
    in_queue = {str(r.id) for r in client.list_runs_from_annotation_queue(queue_id)}
    missing = [str(r.id) for r in runs if str(r.id) not in in_queue]
    for i in range(0, len(missing), 50):
        client.add_runs_to_annotation_queue(queue_id, run_ids=missing[i:i + 50])
    return len(missing)


def add_hints(client: Client, queue_id: Any, timeout: float = 90) -> int:
    """Give sentences recorded before the hint existed a hinted copy in the queue.
    LangSmith keeps a finished run's inputs as they were, so this records a copy
    (same judge verdict and claim_key), queues it and takes the old run out of the
    queue. judge_agreement counts each claim_key once."""
    runs = root_runs(client, PROJECT)
    key = lambda r: metadata(r).get("claim_key")
    hinted = {key(r) for r in runs if "where_to_look" in (r.inputs or {})}
    old = [r for r in runs if "where_to_look" not in (r.inputs or {}) and key(r) not in hinted
           and (r.inputs or {}).get("sentence")]
    new_ids = []
    for r in old:
        i = r.inputs or {}
        refs = [x.strip() for x in (i.get("cited") or "").split(",") if x.strip()]
        meta = {k: v for k, v in metadata(r).items() if not k.startswith(("LANGSMITH_", "ls_", "revision_id"))}
        meta["replaces"] = str(r.id)
        run_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        client.create_run(name="claim_check", run_type="chain", project_name=PROJECT, id=run_id,
                          inputs=item_inputs(i["sentence"], refs, i.get("papers") or ""),
                          outputs=r.outputs or {}, start_time=now, end_time=now, extra={"metadata": meta})
        new_ids.append(run_id)
    if not new_ids:
        return 0
    if hasattr(client, "flush"):
        client.flush()
    deadline = time.monotonic() + timeout
    while len(root_runs(client, PROJECT, ["ID"])) < len(runs) + len(new_ids):
        if time.monotonic() > deadline:
            break
        time.sleep(3)
    for i in range(0, len(new_ids), 50):
        client.add_runs_to_annotation_queue(queue_id, run_ids=new_ids[i:i + 50])
    for r in old:
        client.delete_run_from_annotation_queue(queue_id, run_id=r.id)
    return len(new_ids)


def latest_per_claim(runs: list[Any], labelled: set[str]) -> list[Any]:
    """One run per claim_key: the labelled one if any, else the newest (the hinted copy)."""
    best: dict[str, Any] = {}
    for r in runs:
        k = metadata(r).get("claim_key") or str(r.id)
        rank = (str(r.id) in labelled, r.start_time)
        if k not in best or rank > (str(best[k].id) in labelled, best[k].start_time):
            best[k] = r
    return list(best.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="*", help="LangSmith experiment names whose reviews to label")
    parser.add_argument("--add-hints", action="store_true", help="add reading hints to sentences recorded earlier")
    args = parser.parse_args()

    client = Client()
    if args.add_hints:
        print(f"Queued hinted copies of {add_hints(client, ensure_queue(client).id)} sentences.")
        if not args.experiments:
            return
    if not args.experiments:
        parser.error("give one or more experiment names, or --add-hints")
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
                    inputs=item_inputs(c.text, c.refs, G.paper_lines(c.refs, by_ref, s)),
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
