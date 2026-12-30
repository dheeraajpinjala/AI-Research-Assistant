"""LangSmith evaluation for the research agent.

    python -m evals.run_evals                      # full dataset
    python -m evals.run_evals --limit 3            # quick check
    python -m evals.run_evals --prefix claude-v2   # name the experiment

Needs LangSmith settings in .env (see .env.example) and model credentials. Each
topic is a full agent run, so start with --limit 1 (on Groq's free tier, about a
quarter of a day's requests per topic).

Evaluators:
- citation_grounding   share of citations that point to a retrieved, non-excluded paper (code)
- citation_coverage    share of retrieved papers the review actually cites (code)
- no_invented_refs     1 if the review cites no unknown ref, else 0 (code)
- paper_count          number of papers kept (code)
- key_papers_found     share of the topic's landmark papers (evals/topics.py) that were
                       retrieved; the comment names the missing ones (code)
- numbers_grounded     share of numbers in cited sentences found in a cited abstract (code)
- claims_supported     share of cited sentences the cited abstracts fully support (LLM judge,
                       one call per review; see evals/claims.py)
- judge_*              overall usefulness, faithfulness and criticality (LLM-as-judge)

Both judges use JUDGE_MODEL, a different model from the writer and the in-loop
critic, so the agent isn't graded by the model that wrote the review.
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Any

from langchain.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import Client, evaluate
from pydantic import BaseModel, Field

from evals.claims import claims_supported, numbers_grounded
from evals.topics import DATASET_NAME, KEY_PAPERS, TOPICS
from evals.ls_runs import root_runs
from research_agent import models, papers as P, search_cache
from research_agent.config import get_settings
from research_agent.lead import build_agent, initial_input


def run_agent(inputs: dict[str, Any]) -> dict[str, Any]:
    """Target: one unattended run (the approval pause is auto-approved)."""
    agent = build_agent(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": inputs["topic"][:40]}, "recursion_limit": 200}
    payload: Any = initial_input(inputs["topic"])
    while True:
        agent.invoke(payload, config)
        snap = agent.get_state(config)
        if not snap.interrupts:
            break
        n = sum(len(i.value["action_requests"]) for i in snap.interrupts)
        payload = Command(resume={"decisions": [{"type": "approve"}] * n})
    state = snap.values
    return {
        "review": state.get("draft", ""),
        "papers": P.active_papers(state.get("papers") or {}),
        "store": state.get("papers") or {},
        "critique": state.get("critique") or {},
    }


def citation_grounding(outputs: dict, **_: Any) -> dict:
    check = P.check_citations(outputs["review"], outputs["store"])
    return {"key": "citation_grounding", "score": check["grounding_rate"]}


def citation_coverage(outputs: dict, **_: Any) -> dict:
    check = P.check_citations(outputs["review"], outputs["store"])
    return {"key": "citation_coverage", "score": check["coverage_rate"]}


def no_invented_refs(outputs: dict, **_: Any) -> dict:
    check = P.check_citations(outputs["review"], outputs["store"])
    bad = check["unknown_refs"] + check["excluded_refs_cited"]
    return {"key": "no_invented_refs", "score": int(not bad and bool(check["cited"])),
            "comment": f"bad refs: {bad}" if bad else None}


def paper_count(outputs: dict, **_: Any) -> dict:
    return {"key": "paper_count", "score": len(outputs["papers"])}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def key_papers_found(inputs: dict, outputs: dict, reference_outputs: dict | None = None, **_: Any) -> dict | None:
    """Share of the topic's landmark papers among the retrieved ones (kept or dropped:
    this checks the search, not the lead's choices). None when the topic has no list."""
    wanted = (reference_outputs or {}).get("key_papers") or KEY_PAPERS.get(inputs["topic"])
    if not wanted:
        return None
    titles = [_norm(p.get("title", "")) for p in (outputs.get("store") or {}).values()]
    missing = [w for w in wanted if not any(_norm(w) in t for t in titles)]
    return {"key": "key_papers_found", "score": 1 - len(missing) / len(wanted),
            "comment": ("missing: " + "; ".join(missing)) if missing else "all found"}


class Judgement(BaseModel):
    reasoning: str = Field(description="Two or three sentences justifying the scores")
    usefulness: int = Field(description="1-10: how useful this review is to a graduate student starting on the topic")
    faithfulness: int = Field(description="1-10: claims match the listed abstracts; nothing invented")
    criticality: int = Field(description="1-10: weighs evidence, flags weak methods and disagreements")


JUDGE_PROMPT = """You grade literature reviews written by an AI system. You see the
topic, the papers it retrieved (with abstracts) and the review. Be strict: a fluent
review that over-claims or merely lists papers should score low."""


def llm_judge(inputs: dict, outputs: dict, **_: Any) -> list[dict]:
    if not outputs["review"]:
        return [{"key": f"judge_{k}", "score": 0} for k in ("usefulness", "faithfulness", "criticality")]
    listing = "\n".join(P.format_paper_line(p, abstract_chars=400) for p in outputs["papers"])
    judge = models.structured(models.judge_model(), Judgement)
    j: Judgement = judge.invoke([
        SystemMessage(JUDGE_PROMPT),
        HumanMessage(f"Topic: {inputs['topic']}\n\nPapers:\n{listing}\n\nReview:\n{outputs['review']}"),
    ])
    clamp = lambda v: max(1, min(10, int(v))) / 10
    return [
        {"key": "judge_usefulness", "score": clamp(j.usefulness), "comment": j.reasoning},
        {"key": "judge_faithfulness", "score": clamp(j.faithfulness)},
        {"key": "judge_criticality", "score": clamp(j.criticality)},
    ]


EVALUATORS = [citation_grounding, citation_coverage, no_invented_refs, paper_count, key_papers_found,
              numbers_grounded, claims_supported, llm_judge]


def ensure_dataset(client: Client) -> None:
    """Create the dataset, and keep each example's key papers in step with topics.py
    (updated in place, so earlier experiments keep their example versions)."""
    if not client.has_dataset(dataset_name=DATASET_NAME):
        ds = client.create_dataset(DATASET_NAME, description="Research topics for the multi-agent literature reviewer")
        client.create_examples(dataset_id=ds.id, examples=[
            {"inputs": {"topic": t}, "outputs": {"key_papers": KEY_PAPERS.get(t, [])}} for t in TOPICS])
        return
    stale = [e for e in client.list_examples(dataset_name=DATASET_NAME)
             if (e.outputs or {}).get("key_papers", []) != KEY_PAPERS.get(e.inputs["topic"], [])]
    if stale:
        client.update_examples(dataset_name=DATASET_NAME, updates=[
            {"id": e.id, "outputs": {**(e.outputs or {}), "key_papers": KEY_PAPERS.get(e.inputs["topic"], [])}}
            for e in stale])


def seed_cache_from(client: Client, experiment: str) -> int:
    """Pin each topic in an earlier experiment to the papers it found, so the next
    experiment is a paired comparison on the same papers (and spends no search tokens)."""
    seeded = 0
    for run in root_runs(client, experiment, ["ID", "INPUTS", "OUTPUTS"]):
        topic = (run.inputs or {}).get("topic")
        store = (run.outputs or {}).get("store") or {}
        if not topic or not store:
            continue
        fields = set(P.Paper.model_fields)
        papers = [P.Paper(**{k: v for k, v in p.items() if k in fields}) for p in store.values()]
        search_cache.seed(topic, papers, f"Papers found in experiment {experiment}.")
        seeded += 1
    return seeded


def _experiment_metadata() -> dict[str, Any]:
    """Describes the version under test. `models` fills the experiment view's
    Models column; the rest can be filtered and compared in LangSmith."""
    s = get_settings()
    return {
        "models": sorted({s.lead_model, s.search_model, s.analyst_model, s.writer_model, s.critic_model, s.verifier_model, s.judge_model}),
        "provider": s.provider,
        "lead_model": s.lead_model,
        "judge_model": s.judge_model,
        "pattern": "subagents-as-tools",
        "search_cache": os.getenv("SEARCH_CACHE", "0") == "1",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N topics")
    parser.add_argument("--prefix", default="research-agent", help="experiment name prefix")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--seed-from", metavar="EXPERIMENT",
                        help="reuse the papers an earlier experiment found, for a paired comparison")
    parser.add_argument("--fresh-search", action="store_true",
                        help="search again instead of reusing cached papers for each topic")
    args = parser.parse_args()
    # Reuse each topic's papers from earlier runs (research_agent/search_cache.py), so
    # experiments compare the change under test, not search luck, and skip search tokens.
    if not args.fresh_search:
        os.environ.setdefault("SEARCH_CACHE", "1")

    client = Client()
    if args.seed_from:
        print(f"Pinned {seed_cache_from(client, args.seed_from)} topics to the papers from {args.seed_from}.")

    ensure_dataset(client)
    data = client.list_examples(dataset_name=DATASET_NAME, limit=args.limit)
    results = evaluate(
        run_agent,
        data=data,
        evaluators=EVALUATORS,
        experiment_prefix=args.prefix,
        max_concurrency=args.concurrency,
        metadata=_experiment_metadata(),
        client=client,
    )
    print(results)


if __name__ == "__main__":
    main()
