from types import SimpleNamespace

from evals.judge_agreement import agreement, human_label


def test_human_label_reads_value_or_score():
    assert human_label(SimpleNamespace(value="not supported", score=None)) == "not_supported"
    assert human_label(SimpleNamespace(value=None, score=0.5)) == "partly"
    assert human_label(SimpleNamespace(value=None, score=1)) == "supported"


def test_agreement_scores():
    pairs = [("supported", "supported"), ("partly", "not_supported"),
             ("not_supported", "not_supported"), ("supported", "partly")]
    a = agreement(pairs)
    assert a["n"] == 4 and a["exact"] == 0.5
    assert a["binary"] == 0.75          # only the last pair disagrees on "fully supported"
    assert -1 <= a["kappa"] <= 1
    assert a["confusion"][("partly", "not_supported")] == 1
