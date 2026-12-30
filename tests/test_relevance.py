from dataclasses import replace

from research_agent import papers as P, relevance as R
from research_agent.config import get_settings


class FakeJudge:
    """Scores by a marker in the title: '[3]' -> 3, and so on. Records prompts."""

    def __init__(self, fail=False):
        self.fail, self.prompts = fail, []

    def invoke(self, prompt):
        if self.fail:
            raise RuntimeError("quota")
        self.prompts.append(prompt)
        text = prompt[1][1]
        scores = []
        for n in range(R.BATCH):
            line = next((ln for ln in text.splitlines() if ln.startswith(f"[{n}] ")), None)
            if line:
                scores.append(R.Score(id=n, score=int(line.split("score")[1][0]), reason="fake"))
        return R.Scores(scores=scores)


def paper(title, cites=0):
    return P.Paper(title=title, citations=cites, source="OpenAlex")


def settings(**kw):
    return replace(get_settings(), relevance_check=True, **kw)


def test_keeps_every_relevant_paper_up_to_the_ceiling_with_3s_first():
    ranked = [paper(f"paper {i} score{s}") for i, s in enumerate([2, 0, 3, 1, 2, 3, 2])]
    scores = [2, 0, 3, 1, 2, 3, 2]
    kept, note = R.select(ranked, scores, ceiling=4, floor=3)
    assert [p.title for p in kept] == ["paper 2 score3", "paper 5 score3", "paper 0 score2", "paper 4 score2"]
    assert "5 of 7 candidates closely match" in note and "kept the best 4" in note


def test_niche_topic_is_not_padded_beyond_the_floor_and_says_so():
    ranked = [paper("a score3"), paper("b score1"), paper("c score1"), paper("d score0")]
    kept, note = R.select(ranked, [3, 1, 1, 0], ceiling=10, floor=2)
    assert [p.title for p in kept] == ["a score3", "b score1"]
    assert "Few closely matching papers" in note and "added 1 looser match." in note


def test_keep_relevant_judges_against_the_review_topic():
    found = [paper("transformers for folding score3", 10), paper("cooking score0", 900),
             paper("protein language model score2", 5)]
    judge = FakeJudge()
    token = R.review_topic.set("protein structure prediction")
    try:
        kept, note = R.keep_relevant("protein structure benchmarks", found,
                                     settings(papers_ceiling=10, papers_floor=1), judge=judge)
    finally:
        R.review_topic.reset(token)
    assert {p.title for p in kept} == {"transformers for folding score3", "protein language model score2"}
    assert "Review topic: protein structure prediction" in judge.prompts[0][1][1]
    assert "focus within it: protein structure benchmarks" in judge.prompts[0][1][1]
    assert kept[0].relevance == 1.0


def test_a_failed_check_falls_back_to_the_fixed_cut():
    found = [paper(f"p{i} score2", i) for i in range(10)]
    kept, note = R.keep_relevant("q", found, settings(papers_per_question=4), judge=FakeJudge(fail=True))
    assert len(kept) == 4 and "Relevance check unavailable" in note


def test_check_off_keeps_the_old_fixed_cut():
    found = [paper(f"p{i}", i) for i in range(10)]
    kept, note = R.keep_relevant("q", found, replace(get_settings(), relevance_check=False, papers_per_question=3))
    assert len(kept) == 3 and note == ""


def test_says_when_no_paper_matches_the_exact_setting():
    ranked = [paper("pig mitochondria score2"), paper("human mitochondria score2"), paper("plant nuclear score2")]
    kept, note = R.select(ranked, [2, 2, 2], ceiling=10, floor=3)
    assert len(kept) == 3 and "No paper studies this exact setting" in note
    _, note = R.select(ranked, [3, 2, 2], ceiling=10, floor=3)
    assert "exact setting" not in note

