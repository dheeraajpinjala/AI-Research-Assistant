from evals import claims as C

STORE = {
    "a": {"ref": "P1", "title": "Protein folding", "abstract": "AlphaFold2 reaches a median RMSD of 0.96 Å on CASP14 targets."},
    "b": {"ref": "P2", "title": "Sparse attention", "abstract": "We cut memory use by 1,200 MB with a sparse attention variant."},
    "c": {"ref": "P3", "title": "A paper without an abstract", "abstract": ""},
}

REVIEW = """# Title

## Monomers

AlphaFold2 reached a median RMSD of 0.96 Å [P1]. A sparse variant saves 40% memory [P2]. ESM-2 needs no MSA.
- Memory fell by 1200 MB in 2022 with 3 models [P2].
Unverifiable claim [P3].
"""


def test_extract_claims_keeps_cited_sentences_only():
    claims = C.extract_claims(REVIEW)
    assert [c.refs for c in claims] == [["P1"], ["P2"], ["P2"], ["P3"]]
    assert all("ESM-2" not in c.text for c in claims)
    assert all(not c.text.startswith("#") for c in claims)


def test_extract_numbers_skips_names_years_and_small_counts():
    assert C.extract_numbers("AlphaFold2 and ESM-2 reached 0.96 Å in 2022 with 3 models [P1]") == ["0.96"]
    assert C.extract_numbers("saves 40% and 1,200 MB [P2]") == ["40", "1200"]


def test_number_in_matches_whole_numbers_only():
    assert C.number_in("0.96", "a median RMSD of 0.96 Å")
    assert C.number_in("1200", "by 1,200 MB")
    assert not C.number_in("0.9", "a median RMSD of 0.96 Å")
    assert not C.number_in("96", "a median RMSD of 0.96 Å")


def test_numbers_grounded_reports_missing_numbers():
    result = C.numbers_grounded({"review": REVIEW, "store": STORE})
    # 0.96 (found), 40 (missing), 1200 (found, written 1,200 in the abstract)
    assert result["score"] == round(2 / 3, 3)
    assert "40 in" in result["comment"]


def test_claims_supported_scores_one_verdict_per_claim(monkeypatch):
    def fake_judge(claims, abstracts):
        assert [c.refs for c in claims] == [["P1"], ["P2"], ["P2"], ["P3"]]  # P3: title only
        return {
            1: C.ClaimVerdict(id=1, verdict="supported", reason="stated"),
            2: C.ClaimVerdict(id=2, verdict="not_supported", reason="no 40% in abstract"),
        }  # claims 3 and 4 skipped by the judge

    monkeypatch.setattr(C, "judge_claims", fake_judge)
    supported, checked = C.claims_supported({"review": REVIEW, "store": STORE})
    assert supported["score"] == 0.5
    assert checked["score"] == 2
    assert "skipped 2" in supported["comment"]
    assert "not_supported" in supported["comment"]


def test_key_papers_found_matches_title_fragments():
    from evals.run_evals import key_papers_found
    store = {"a": {"title": "Graph WaveNet for Deep Spatial-Temporal Graph Modeling"},
             "b": {"title": "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting",
                   "excluded": True}}
    r = key_papers_found({"topic": "graph neural networks for traffic forecasting"}, {"store": store})
    assert round(r["score"], 2) == 0.67 and "spatio-temporal graph convolutional" in r["comment"]
    assert key_papers_found({"topic": "an unlisted topic"}, {"store": store}) is None
    own = key_papers_found({"topic": "x"}, {"store": store}, reference_outputs={"key_papers": ["graph wavenet"]})
    assert own["score"] == 1.0 and own["comment"] == "all found"


def test_groq_max_tokens_shrinks_to_fit_the_per_request_limit():
    from research_agent.models import fit_max_tokens
    assert fit_max_tokens(3000, 4000) == 4000            # short prompt: unchanged
    assert fit_max_tokens(13000, 4000) == 8000 - 13000 // 3 - 300   # long prompt: shrinks
    assert fit_max_tokens(40000, 4000) == 512           # never below a usable floor
