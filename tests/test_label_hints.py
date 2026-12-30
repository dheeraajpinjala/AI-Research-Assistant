"""The reading hint in the labelling queue: code only, never the judge's verdict."""

from evals.label_claims import abstracts_from_lines, closest_passage, where_to_look

PAPERS = (
    "[P1] Graph networks for traffic - Li, Wu (2021). KDD. Citations: 40.\n"
    "    Abstract: We study road networks. Our graph model cuts traffic forecasting error by 12.5% on two city datasets. Code is public.\n"
    "[P2] A survey of transformers - Kim (2023). arXiv. Citations: 3."
)


def test_reads_abstracts_per_paper():
    assert abstracts_from_lines(PAPERS) == {"P1": "We study road networks. Our graph model cuts traffic forecasting "
                                                  "error by 12.5% on two city datasets. Code is public."}


def test_points_to_the_sentence_sharing_most_words():
    passage, shared = closest_passage("Graph models reduce traffic forecasting error [P1].",
                                      abstracts_from_lines(PAPERS)["P1"])
    assert passage.startswith("Our graph model cuts")
    assert {"traffic", "forecasting", "error"} <= set(shared)


def test_hint_covers_each_ref_and_number():
    hint = where_to_look("Graph models cut traffic forecasting error by 12.5% and 30% [P1][P2].", ["P1", "P2"], PAPERS)
    assert 'P1: closest passage "Our graph model cuts' in hint
    assert "P2: no abstract" in hint
    assert "12.5 (in P1)" in hint and "30 (not in the cited papers' text)" in hint
    assert "supported" not in hint.lower()


def test_no_passage_when_nothing_overlaps():
    hint = where_to_look("Bananas ripen faster in warm rooms [P1].", ["P1"], PAPERS)
    assert "P1: no sentence in the abstract shares much wording" in hint


def test_counts_each_claim_once_preferring_the_labelled_copy():
    from datetime import datetime
    from types import SimpleNamespace as NS
    from evals.label_claims import latest_per_claim
    meta = lambda k: {"metadata": {"claim_key": k}}
    old = NS(id="a", extra=meta("r:1"), start_time=datetime(2026, 1, 1))
    new = NS(id="b", extra=meta("r:1"), start_time=datetime(2026, 1, 2))
    other = NS(id="c", extra=meta("r:2"), start_time=datetime(2026, 1, 1))
    assert {r.id for r in latest_per_claim([old, new, other], set())} == {"b", "c"}
    assert {r.id for r in latest_per_claim([old, new, other], {"a"})} == {"a", "c"}
