"""Relevance labels for the retrieval baseline's candidates: a strong model labels
every paper, a person checks a sample, and the labels become the answer key for
choosing a cut-off and testing a cheaper relevance check.

    .venv/bin/python -m evals.label_relevance             # AI labels all candidates (resumes)
    .venv/bin/python -m evals.label_relevance --check     # you label 30 papers, blind
    .venv/bin/python -m evals.label_relevance --agreement # how often you and the model agree
    .venv/bin/python -m evals.label_relevance --test-check # the app's cheaper check vs these labels

Reads .cache/retrieval_baseline/candidates.json (from evals.retrieval_baseline).
Labels are saved after every batch, so an interrupted run (or Groq's daily limit)
loses nothing: run it again to continue.

Scale, judged against the review topic, not the sub-question:
  3  directly about the topic: a review of it would discuss this paper
  2  closely related: useful background, a key method or a direct comparison
  1  shares words or a field, but studies a different problem
  0  unrelated
Relevant means 2 or 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# The same rubric and reply shape the app's relevance check uses.
from research_agent.relevance import RUBRIC, Scores

DIR = Path(".cache/retrieval_baseline")
CANDIDATES = DIR / "candidates.json"
AI_LABELS = DIR / "ai_labels.json"
HUMAN_LABELS = DIR / "human_labels.json"
# One file per rubric version, so changing the rubric scores the papers afresh.
CHECK_SCORES = DIR / f"check_scores-{hashlib.sha1(RUBRIC.encode()).hexdigest()[:8]}.json"
LABEL_MODEL = "openai/gpt-oss-120b"
BATCH = 12
ABSTRACT_CHARS = 450
SPOT_CHECK = 30

def pair_key(topic: str, paper_key: str) -> str:
    return f"{topic}||{paper_key}"


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def items() -> list[dict]:
    out = []
    for t in load_json(CANDIDATES, []):
        for p in t["papers"]:
            out.append({"topic": t["topic"], **p, "pair": pair_key(t["topic"], p["key"])})
    return out


def ai_label() -> None:
    from groq import RateLimitError
    from research_agent import models

    labels: dict = load_json(AI_LABELS, {})
    todo = [i for i in items() if i["pair"] not in labels]
    print(f"{len(labels)} labelled already, {len(todo)} to go.", flush=True)
    judge = models.structured(models.chat_model(LABEL_MODEL, "low", max_tokens=2500), Scores)

    by_topic: dict[str, list[dict]] = {}
    for i in todo:
        by_topic.setdefault(i["topic"], []).append(i)
    batches = [(t, ps[n:n + BATCH]) for t, ps in by_topic.items() for n in range(0, len(ps), BATCH)]

    for b, (topic, batch) in enumerate(batches, 1):
        papers = "\n\n".join(
            f"[{n}] {p['title']} ({p.get('year') or 'n.d.'})\n{(p.get('abstract') or 'No abstract.')[:ABSTRACT_CHARS]}"
            for n, p in enumerate(batch))
        prompt = [("system", RUBRIC), ("user", f"Review topic: {topic}\n\nPapers:\n\n{papers}")]
        try:
            result: Scores = judge.invoke(prompt)
        except RateLimitError as exc:
            if "per day" in str(exc) or "TPD" in str(exc) or "RPD" in str(exc):
                print(f"Groq's daily limit reached after {len(labels)} labels. Run again tomorrow to continue.")
                return
            raise
        got = {s.id: s for s in result.scores if 0 <= s.id < len(batch)}
        for n, p in enumerate(batch):
            if n in got:
                labels[p["pair"]] = {"score": got[n].score, "reason": got[n].reason}
        AI_LABELS.write_text(json.dumps(labels, indent=1))
        missed = len(batch) - len(got)
        print(f"batch {b}/{len(batches)}: {len(got)} labelled{f', {missed} missed (retried next run)' if missed else ''}"
              f" — {topic[:40]}", flush=True)
        time.sleep(20)  # stay under the free tier's 8k tokens a minute
    print(f"Done: {len(labels)} papers labelled. Next: --check")


def pick_sample(labels: dict) -> list[dict]:
    """Mostly the model's unsure middle (1 and 2), where its mistakes would be."""
    rng = random.Random(7)
    pool = [i for i in items() if i["pair"] in labels]
    want = {0: 5, 1: 10, 2: 10, 3: 5}
    sample = []
    for s, n in want.items():  # spread each score's share evenly across topics
        per_topic: dict[str, list[dict]] = {}
        for i in pool:
            if labels[i["pair"]]["score"] == s:
                per_topic.setdefault(i["topic"], []).append(i)
        for group in per_topic.values():
            rng.shuffle(group)
        while n and any(per_topic.values()):
            for group in per_topic.values():
                if group and n:
                    sample.append(group.pop())
                    n -= 1
    rng.shuffle(sample)
    return sample


def check() -> None:
    labels = load_json(AI_LABELS, {})
    if not labels:
        sys.exit("No AI labels yet: run without --check first.")
    human: dict = load_json(HUMAN_LABELS, {})
    sample = [i for i in pick_sample(labels) if i["pair"] not in human]
    print(f"{len(sample)} papers to check. For each: would a literature review on this topic")
    print("include it?  y = yes   n = no   ? = can't tell (skipped)   q = save and quit\n")
    for k, p in enumerate(sample, 1):
        print("─" * 72)
        print(f"{k}/{len(sample)}  TOPIC: {p['topic']}\n")
        print(f"{p['title']} ({p.get('year') or 'n.d.'})")
        print((p.get("abstract") or "No abstract.")[:900], "\n")
        if p.get("url"):
            print(p["url"])
        while (a := input("include? [y/n/?/q] ").strip().lower()) not in {"y", "n", "?", "q"}:
            pass
        if a == "q":
            break
        if a != "?":
            human[p["pair"]] = a == "y"
            HUMAN_LABELS.write_text(json.dumps(human, indent=1))
    agreement()


def agreement() -> None:
    labels, human = load_json(AI_LABELS, {}), load_json(HUMAN_LABELS, {})
    both = [k for k in human if k in labels]
    if not both:
        sys.exit("No papers labelled by both yet.")
    agree = [k for k in both if (labels[k]["score"] >= 2) == human[k]]
    print(f"\nYou and the model agree on {len(agree)} of {len(both)} papers ({len(agree) / len(both):.0%}).")
    for k in both:
        if k not in agree:
            topic, _ = k.split("||", 1)
            title = next(i["title"] for i in items() if i["pair"] == k)
            print(f"  you: {'yes' if human[k] else 'no ':<3}  model: {labels[k]['score']}  {title[:60]}"
                  f"\n      model's reason: {labels[k]['reason']}")


def test_check() -> None:
    """Score the labelled papers with the app's relevance check (RELEVANCE_MODEL,
    a smaller model) and compare it with the big model's labels and yours."""
    from groq import RateLimitError
    from research_agent import relevance as R
    from research_agent.config import get_settings
    from research_agent.papers import Paper

    labels, human = load_json(AI_LABELS, {}), load_json(HUMAN_LABELS, {})
    got: dict = load_json(CHECK_SCORES, {})
    s = get_settings()
    judge = R.judge_model(s)
    by_topic: dict[str, list[dict]] = {}
    for i in items():
        if i["pair"] in labels and i["pair"] not in got:
            by_topic.setdefault(i["topic"], []).append(i)
    print(f"Checking with {s.relevance_model}: {len(got)} done, {sum(map(len, by_topic.values()))} to go.", flush=True)
    for topic, group in by_topic.items():
        for n in range(0, len(group), R.BATCH):
            batch = group[n:n + R.BATCH]
            papers = [Paper(title=i["title"], year=i.get("year"), abstract=i.get("abstract"), source=i["source"])
                      for i in batch]
            try:
                scores = R.score_papers(topic, papers, judge=judge)
            except RateLimitError as exc:
                if any(w in str(exc) for w in ("per day", "TPD", "RPD")):
                    print("Groq's daily limit reached; run again later to continue.")
                    break
                raise
            for i, sc in zip(batch, scores):
                if sc is not None:
                    got[i["pair"]] = sc
            CHECK_SCORES.write_text(json.dumps(got))
            print(f"  {len(got)} scored — {topic[:40]}", flush=True)
            time.sleep(10)

    both = [k for k in got if k in labels]
    if not both:
        return
    big = {k: labels[k]["score"] >= 2 for k in both}
    small = {k: got[k] >= 2 for k in both}
    tp = sum(big[k] and small[k] for k in both)
    agree = sum(big[k] == small[k] for k in both)
    print(f"\n{s.relevance_model} vs {LABEL_MODEL} on {len(both)} papers: agree on {agree / len(both):.0%}")
    print(f"  precision {tp / max(1, sum(small.values())):.0%} (of papers it keeps, share the big model keeps)")
    print(f"  recall    {tp / max(1, sum(big.values())):.0%} (of papers the big model keeps, share it keeps)")
    hb = [k for k in human if k in got]
    if hb:
        ha = sum((got[k] >= 2) == human[k] for k in hb)
        print(f"  vs your labels: agree on {ha} of {len(hb)} (the big model agreed on "
              f"{sum((labels[k]['score'] >= 2) == human[k] for k in hb)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="label a blind sample yourself")
    g.add_argument("--agreement", action="store_true", help="compare your labels with the model's")
    g.add_argument("--test-check", action="store_true", help="test the app's relevance check against the labels")
    args = ap.parse_args()
    load_dotenv()
    if args.check:
        check()
    elif args.agreement:
        agreement()
    elif args.test_check:
        test_check()
    else:
        ai_label()


if __name__ == "__main__":
    main()
