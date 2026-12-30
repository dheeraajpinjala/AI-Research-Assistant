"""Where a run's tokens went, by step and model, from its LangSmith trace.

    python -m evals.token_report groq-baseline-aa216cd7        # an experiment's latest run
    python -m evals.token_report research-assistant-local      # the latest run from the web UI
    python -m evals.token_report research-assistant-local --thread <id>   # a whole web-UI review

A web-UI review is several traces (before and after the approval pause), so use
--thread to add them up.

Reads LangSmith only; it calls no model. Use it after a live run to check the
token budget (Groq's free tier allows about 200,000 tokens a day per model).
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from langsmith import Client

import research_agent.config  # noqa: F401 - loads .env
from evals.ls_runs import WINDOW, metadata

STEPS = ("research", "analyze_literature", "write_review", "critique_review")


def thread_runs(client: Client, project: str, thread_id: str) -> list[Any]:
    """Every run in every trace of one web-UI review (one LangGraph thread)."""
    pid = str(client.read_project(project_name=project).id)
    since = datetime.now(timezone.utc) - WINDOW

    async def fetch(**kw: Any) -> list[Any]:
        return [r async for r in client.runs.query(project_ids=[pid], min_start_time=since, page_size=100, **kw)]

    roots = asyncio.run(fetch(is_root=True, selects=["ID", "METADATA", "EXTRA"]))
    out: list[Any] = []
    for root in roots:
        if metadata(root).get("thread_id") == thread_id:
            out += trace_runs(client, project, str(root.id))
    return out


def trace_runs(client: Client, project: str, trace_id: str | None) -> list[Any]:
    pid = str(client.read_project(project_name=project).id)
    since = datetime.now(timezone.utc) - WINDOW

    async def fetch(**kw: Any) -> list[Any]:
        return [r async for r in client.runs.query(project_ids=[pid], min_start_time=since, page_size=100, **kw)]

    if trace_id is None:
        roots = asyncio.run(fetch(is_root=True, include_subtree_usage=True, selects=["ID", "NAME", "START_TIME", "TOTAL_TOKENS"]))
        roots = [r for r in roots if (r.total_tokens or 0) > 0]
        if not roots:
            raise SystemExit(f"No run with token usage in '{project}'.")
        trace_id = str(max(roots, key=lambda r: r.start_time).id)
    return asyncio.run(fetch(trace_id=trace_id, selects=[
        "ID", "NAME", "RUN_TYPE", "PARENT_RUN_IDS", "PROMPT_TOKENS", "COMPLETION_TOKENS",
        "TOTAL_TOKENS", "METADATA", "EXTRA", "START_TIME"]))


def report(runs: list[Any]) -> list[tuple[str, str, int, int, int]]:
    """(step, model, calls, input tokens, output tokens), biggest first."""
    names = {str(r.id): r.name for r in runs}
    rows: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in runs:
        if r.run_type != "llm":
            continue
        parents = [names.get(str(p), "") for p in (r.parent_run_ids or [])]
        step = next((s for s in STEPS if s in parents), "lead")
        model = metadata(r).get("ls_model_name", "?")
        row = rows[(step, model)]
        row[0] += 1
        row[1] += r.prompt_tokens or 0
        row[2] += r.completion_tokens or 0
    return sorted(((s, m, *v) for (s, m), v in rows.items()), key=lambda x: -(x[3] + x[4]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", help="LangSmith project or experiment name")
    parser.add_argument("--trace", help="a trace id (default: the latest run with token usage)")
    parser.add_argument("--thread", help="a web-UI review's thread id: adds up all its traces")
    args = parser.parse_args()
    client = Client()
    runs = thread_runs(client, args.project, args.thread) if args.thread else trace_runs(client, args.project, args.trace)
    rows = report(runs)
    total = sum(r[3] + r[4] for r in rows) or 1
    print(f"{'step':20s} {'model':24s} {'calls':>5s} {'input':>8s} {'output':>7s} {'share':>6s}")
    for step, model, calls, tin, tout in rows:
        print(f"{step:20s} {model:24s} {calls:5d} {tin:8d} {tout:7d} {(tin + tout) / total:6.0%}")
    by_model: dict[str, int] = defaultdict(int)
    for _, model, _, tin, tout in rows:
        by_model[model] += tin + tout
    print(f"\nTotal {total:,} tokens. By model: " + ", ".join(f"{m} {t:,}" for m, t in sorted(by_model.items())))


if __name__ == "__main__":
    main()
