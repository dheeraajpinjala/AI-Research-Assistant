from research_agent import papers as P


def make(title, doi=None, citations=0, year=2024, abstract="", source="test"):
    return P.Paper(title=title, doi=doi, citations=citations, year=year, abstract=abstract, source=source)


def test_paper_key_prefers_doi_and_normalises():
    assert P.paper_key(make("X", doi="https://doi.org/10.1/ABC")) == "doi:10.1/abc"
    assert P.paper_key(make("Deep  Learning: A Survey!")) == "title:deep learning a survey"


def test_dedupe_keeps_richest_record():
    a = make("Protein folding with transformers", citations=3)
    b = make("Protein Folding with Transformers.", citations=40, abstract="An abstract")
    (kept,) = P.dedupe([a, b])
    assert kept.citations == 40 and kept.abstract == "An abstract"


def test_merge_papers_assigns_refs_and_merges():
    store = P.merge_papers({}, {"k1": {"title": "A", "found_by": ["q1"]}, "k2": {"title": "B"}})
    assert store["k1"]["ref"] == "P1" and store["k2"]["ref"] == "P2"
    store = P.merge_papers(store, {"k1": {"title": "A", "found_by": ["q2"], "citations": 9}, "k3": {"title": "C"}})
    assert store["k1"]["ref"] == "P1"
    assert store["k1"]["found_by"] == ["q1", "q2"] and store["k1"]["citations"] == 9
    assert store["k3"]["ref"] == "P3"
    store = P.merge_papers(store, {"k2": {"excluded": True}})
    assert store["k2"]["excluded"] is True and store["k2"]["title"] == "B"


def test_rank_prefers_relevant_then_cited():
    papers = [
        make("Cooking pasta at altitude", citations=5000),
        make("Transformer models for protein structure prediction", citations=10),
        make("Protein folding with attention mechanisms", citations=200),
    ]
    top = P.rank("transformer protein folding", papers, keep=2)
    assert all("protein" in p.title.lower() for p in top)


def test_rank_min_year_filter():
    papers = [make("protein folding old", year=2010), make("protein folding new", year=2025)]
    assert [p.title for p in P.rank("protein folding", papers, keep=5, min_year=2020)] == ["protein folding new"]


def test_check_citations_flags_unknown_and_excluded():
    store = P.merge_papers({}, {"a": {"title": "A"}, "b": {"title": "B"}, "c": {"title": "C"}})
    store = P.merge_papers(store, {"c": {"excluded": True}})
    result = P.check_citations("Claims [P1] and [P1][P3] and [P9].", store)
    assert result["cited"] == ["P1", "P3", "P9"]
    assert result["unknown_refs"] == ["P9"]
    assert result["excluded_refs_cited"] == ["P3"]
    assert result["uncited_refs"] == ["P2"]
    assert result["grounding_rate"] == round(1 / 3, 3)


def test_bibliography_lists_only_cited():
    store = P.merge_papers({}, {"a": {"title": "Alpha", "authors": ["Ann Lee"], "year": 2023,
                                      "doi": "10.1/x", "source": "OpenAlex"},
                                "b": {"title": "Beta", "source": "arXiv"}})
    bib = P.bibliography("See [P1].", store)
    assert "Alpha" in bib and "https://doi.org/10.1/x" in bib and "Beta" not in bib


def test_normalize_citations():
    from research_agent.papers import normalize_citations
    valid = {"P1", "P2", "P3", "P8"}
    text = "RAG (P1) helps; see (P2, P8) and P3’s method. Already [P1]. Unknown (P99) and P42. **P2 (Stable)**"
    out = normalize_citations(text, valid)
    assert out == ("RAG [P1] helps; see [P2][P8] and [P3]’s method. Already [P1]. "
                   "Unknown (P99) and P42. **[P2] (Stable)**")
    assert normalize_citations("(P1, P99)", valid) == "([P1], P99)"


def test_markup_is_stripped_from_abstracts_and_titles():
    p = P.Paper(title="Graph <i>neural</i> networks", source="x",
                abstract="<jats:title>Abstract</jats:title> <jats:p>Accurate &amp; fast traffic prediction.</jats:p>")
    assert p.title == "Graph neural networks"
    assert p.abstract == "Accurate & fast traffic prediction."
    assert P.Paper(title="t", source="x", abstract="Abstract: Plain text.").abstract == "Plain text."
