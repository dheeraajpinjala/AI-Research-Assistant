"""How often does the claim judge agree with you?

    python -m evals.judge_agreement

Reads your `human_verdict` labels from the `claim-labels` project (see
evals/label_claims.py) and compares them with the judge's verdicts. Prints the
share of exact matches, the share that agree on "fully supported or not" (what
`claims_supported` counts), a confusion table and the disagreements to read.
No model is called.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from langsmith import Client

from evals.ls_runs import root_runs
from evals.label_claims import FEEDBACK_KEY, PROJECT, VERDICT_SCORE, latest_per_claim

LABELS = ["supported", "partly", "not_supported"]
_BY_SCORE = {v: k for k, v in VERDICT_SCORE.items()}


def human_label(feedback: Any) -> str | None:
    """A categorical label comes back as a value (1, 0.5, 0) and/or its label text."""
    if feedback.value:
        text = str(feedback.value).strip().lower().replace(" ", "_")
        if text in LABELS:
            return text
    if feedback.score is not None:
        return _BY_SCORE.get(float(feedback.score))
    return None


def agreement(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """pairs: (human, judge). Exact agreement, binary agreement on 'supported',
    and Cohen's kappa for the exact labels (agreement beyond chance)."""
    n = len(pairs)
    exact = sum(h == j for h, j in pairs) / n
    binary = sum((h == "supported") == (j == "supported") for h, j in pairs) / n
    hc, jc = Counter(h for h, _ in pairs), Counter(j for _, j in pairs)
    chance = sum(hc[l] * jc[l] for l in LABELS) / (n * n)
    kappa = (exact - chance) / (1 - chance) if chance < 1 else 1.0
    return {"n": n, "exact": exact, "binary": binary, "kappa": kappa,
            "confusion": Counter(pairs)}


def main() -> None:
    client = Client()
    runs = root_runs(client, PROJECT) if client.has_project(PROJECT) else []
    if not runs:
        print(f"No sentences in '{PROJECT}' yet. Run: python -m evals.label_claims <experiment>")
        return
    labels: dict[str, str] = {}
    for fb in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=[FEEDBACK_KEY]):
        if (label := human_label(fb)) is not None:
            labels[str(fb.run_id)] = label
    runs = latest_per_claim(runs, set(labels))  # hinted copies repeat a claim; count it once
    labels = {k: v for k, v in labels.items() if k in {str(r.id) for r in runs}}

    pairs, rows = [], []
    for r in runs:
        judge = (r.outputs or {}).get("judge_verdict")
        human = labels.get(str(r.id))
        if human and judge in LABELS:
            pairs.append((human, judge))
            if human != judge:
                rows.append((human, judge, (r.inputs or {}).get("sentence", ""), (r.outputs or {}).get("judge_reason", "")))

    print(f"{len(labels)} of {len(runs)} sentences labelled.")
    if not pairs:
        print("Label some sentences in the 'claim-check-labels' queue first.")
        return
    a = agreement(pairs)
    print(f"Exact agreement:            {a['exact']:.0%}  (n={a['n']})")
    print(f"Agree on 'fully supported': {a['binary']:.0%}  (what claims_supported counts)")
    print(f"Cohen's kappa:              {a['kappa']:.2f}  (0 = chance, 1 = perfect)")
    print("\nRows: your label. Columns: judge.")
    print(f"{'':16s}" + "".join(f"{l:>15s}" for l in LABELS))
    for h in LABELS:
        print(f"{h:16s}" + "".join(f"{a['confusion'][(h, j)]:>15d}" for j in LABELS))
    if rows:
        print("\nDisagreements:")
        for human, judge, sentence, reason in rows[:20]:
            print(f"- you: {human}, judge: {judge}\n  {sentence[:200]}\n  judge's reason: {reason}")


if __name__ == "__main__":
    main()
