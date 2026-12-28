"""Command-line runner: streams progress, handles approval pauses, saves the review.

    python main.py "transformer architectures for protein folding"
    python main.py --resume <thread-id>          # continue a paused or crashed run
    python main.py "topic" --auto-approve        # no human pause (used by evals)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from research_agent import papers as P
from research_agent.config import get_settings
from research_agent.lead import build_agent, initial_input


_seen_calls: set[str] = set()


def _print_update(node: str, update: Any) -> None:
    """One line per meaningful step, from stream_mode="updates"."""
    if not isinstance(update, dict):
        return
    for msg in update.get("messages", []) or []:
        kind = getattr(msg, "type", "")
        if kind == "ai":
            for call in getattr(msg, "tool_calls", []) or []:
                if call["id"] in _seen_calls:  # the approval middleware re-emits the message
                    continue
                _seen_calls.add(call["id"])
                args = ", ".join(f"{k}={str(v)[:70]!r}" for k, v in call["args"].items() if k != "todos")
                print(f"  → {call['name']}({args})")
            if msg.text and not msg.tool_calls:
                print(f"\nLEAD:\n{msg.text}\n")
        elif kind == "tool":
            first = str(msg.content).splitlines()[0] if msg.content else ""
            print(f"    ← {msg.name}: {first[:160]}")


def _ask_decision(request: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 70 + "\nAPPROVAL NEEDED\n" + "=" * 70)
    print(request.get("description", ""))
    print("\n[a]pprove  ·  [r]eject with feedback  ·  [e]dit the writing instructions")
    while True:
        choice = input("> ").strip().lower()
        if choice in ("a", "approve", ""):
            return {"type": "approve"}
        if choice in ("r", "reject"):
            feedback = input("Feedback for the lead (e.g. 'drop P4 and research X first'): ").strip()
            return {"type": "reject", "message": feedback or "Rejected by the reviewer."}
        if choice in ("e", "edit"):
            instructions = input("New writing instructions: ").strip()
            return {"type": "edit", "edited_action": {"name": request["name"],
                                                       "args": {"instructions": instructions}}}
        print("Please type a, r or e.")


def run(topic: str | None, thread_id: str | None, auto_approve: bool) -> dict[str, Any]:
    settings = get_settings()
    thread_id = thread_id or uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 200,
              "run_name": "research_lead", "metadata": {"topic": topic or ""}}

    with SqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
        agent = build_agent(checkpointer=checkpointer, settings=settings)
        snapshot = agent.get_state(config)
        if topic and not snapshot.values:
            payload: Any = initial_input(topic)
        elif snapshot.next:
            print(f"Resuming thread {thread_id} (paused at {snapshot.next}).")
            payload = None  # resume from the checkpoint
        else:
            sys.exit(f"Thread {thread_id} has nothing to resume. Start a new run with a topic.")

        print(f"Thread: {thread_id}  (resume with: python main.py --resume {thread_id})")
        while True:
            interrupts = []
            for chunk in agent.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        interrupts.extend(update)
                    else:
                        _print_update(node, update)
            if not interrupts:
                break
            decisions = []
            try:
                for intr in interrupts:
                    for request in intr.value["action_requests"]:
                        decisions.append({"type": "approve"} if auto_approve else _ask_decision(request))
            except (EOFError, KeyboardInterrupt):
                sys.exit(f"\nPaused. Progress is saved; continue with: python main.py --resume {thread_id}")
            payload = Command(resume={"decisions": decisions})

        state = agent.get_state(config).values
    path = save_review(state, thread_id, settings.output_dir)
    if path:
        print(f"\nReview saved to {path}")
    return state


def save_review(state: dict[str, Any], thread_id: str, output_dir: str) -> Path | None:
    draft = state.get("draft")
    if not draft:
        print("\nNo draft was produced.")
        return None
    store = state.get("papers") or {}
    critique = state.get("critique") or {}
    slug = re.sub(r"[^a-z0-9]+", "-", state.get("topic", "review").lower()).strip("-")[:60]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{slug}-{thread_id}.md"
    parts = [draft.rstrip(), "\n## References\n", P.bibliography(draft, store)]
    if critique:
        parts += ["\n---\n", "## Automated review scores\n",
                  "| Coverage | Grounding | Synthesis | Critical depth | Structure | Verdict |",
                  "|---|---|---|---|---|---|",
                  f"| {critique.get('coverage')} | {critique.get('grounding')} | {critique.get('synthesis')} | "
                  f"{critique.get('critical_depth')} | {critique.get('structure')} | {critique.get('verdict')} |",
                  f"\nCitation check: {json.dumps(critique.get('citation_check', {}))}"]
    path.write_text("\n".join(parts) + "\n")
    (out / f"{slug}-{thread_id}.papers.json").write_text(
        json.dumps(P.active_papers(store), indent=2, ensure_ascii=False))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent literature review (Claude + LangGraph).")
    parser.add_argument("topic", nargs="*", help="research topic")
    parser.add_argument("--resume", metavar="THREAD_ID", help="resume a paused or interrupted run")
    parser.add_argument("--auto-approve", action="store_true", help="skip the human approval pause")
    args = parser.parse_args()
    topic = " ".join(args.topic).strip() or None
    if not topic and not args.resume:
        parser.error("give a topic, or --resume THREAD_ID")
    run(topic, args.resume, args.auto_approve)


if __name__ == "__main__":
    main()
