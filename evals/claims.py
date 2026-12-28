"""Claim-level faithfulness checks for a finished review (LangSmith evaluators).

Each sentence that cites a paper ([P3]) is one claim, checked against the papers
it cites: title, authors, year, venue and abstract, as the writer saw them.

- numbers_grounded   code, free: share of numbers in cited sentences that also
                     appear in a cited paper. Years and small counts are skipped.
- claims_supported   LLM judge (JUDGE_MODEL, not the writer's model): share of
                     claims the cited papers fully support. All claims go in one
                     call, and every claim must get exactly one verdict.

Extraction and grading live in research_agent/grounding.py, shared with the
writer's own fix-up step. Both checks only know abstracts, not full papers.
"""

from __future__ import annotations

from typing import Any

from research_agent import grounding as G, models
from research_agent.grounding import (  # re-exported for tests and callers
    ClaimVerdict, extract_claims, extract_numbers, number_in,
)

__all__ = ["ClaimVerdict", "claims_supported", "extract_claims", "extract_numbers",
           "judge_claims", "number_in", "numbers_grounded"]


def _short(text: str, n: int = 110) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def numbers_grounded(outputs: dict, **_: Any) -> dict:
    by_ref = G.papers_by_ref(outputs["store"])
    checked, missing = 0, []
    for claim in G.extract_claims(outputs["review"]):
        checked += len(claim.numbers)
        for n in G.missing_numbers(claim, by_ref):
            missing.append(f"{n} in \"{_short(claim.text)}\" ({', '.join(claim.refs)})")
    if not checked:
        return {"key": "numbers_grounded", "score": None, "comment": "No numbers to check in cited sentences."}
    comment = (f"{len(missing)} of {checked} numbers not found in the cited papers:\n- "
               + "\n- ".join(missing[:10])) if missing else f"All {checked} numbers found in the cited papers."
    return {"key": "numbers_grounded", "score": round(1 - len(missing) / checked, 3), "comment": comment}


def judge_claims(claims: list[G.Claim], by_ref: dict[str, dict[str, Any]]) -> dict[int, ClaimVerdict]:
    return G.check_claims(claims, by_ref, models.judge_model())


def claims_supported(outputs: dict, **_: Any) -> list[dict]:
    by_ref = G.papers_by_ref(outputs["store"])
    claims = [c for c in G.extract_claims(outputs["review"]) if G.checkable(c, by_ref)][:G.MAX_CLAIMS]
    if not claims:
        return [{"key": "claims_supported", "score": None, "comment": "No checkable claims."}]

    verdicts = judge_claims(claims, by_ref)
    by_kind: dict[str, list[G.Claim]] = {"supported": [], "partly": [], "not_supported": []}
    for c in claims:
        if c.id in verdicts:
            by_kind[verdicts[c.id].verdict].append(c)
    graded = sum(len(v) for v in by_kind.values())
    score = round(len(by_kind["supported"]) / graded, 3) if graded else None

    lines = [f"{len(by_kind['supported'])} supported, {len(by_kind['partly'])} partly, "
             f"{len(by_kind['not_supported'])} not supported, of {graded} claims graded."]
    if graded < len(claims):
        lines.append(f"The judge skipped {len(claims) - graded} claims.")
    for kind in ("not_supported", "partly"):
        for c in by_kind[kind][:8]:
            lines.append(f"- {kind}: \"{_short(c.text)}\" ({', '.join(c.refs)}): {_short(verdicts[c.id].reason, 220)}")
    return [
        {"key": "claims_supported", "score": score, "comment": "\n".join(lines)},
        {"key": "claims_checked", "score": graded},
    ]
