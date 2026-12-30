"""Parsers for each database, tested on small sample payloads (no network)."""

from research_agent import sources as S

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-02T00:00:00Z</published>
    <title>Attention for
      Protein Folding</title>
    <summary>We study attention.</summary>
    <author><name>Ann Lee</name></author>
    <author><name>Bo Chen</name></author>
    <arxiv:doi>10.1234/abc</arxiv:doi>
  </entry>
</feed>"""

PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation>
  <PMID>123</PMID>
  <Article><Journal><Title>Nature Methods</Title></Journal>
    <ArticleTitle>Deep learning for <i>protein</i> design</ArticleTitle>
    <Abstract><AbstractText>Part one.</AbstractText><AbstractText>Part two.</AbstractText></Abstract>
    <AuthorList><Author><LastName>Lee</LastName><ForeName>Ann</ForeName></Author></AuthorList>
    <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
  </Article></MedlineCitation>
  <PubmedData><ArticleIdList><ArticleId IdType="doi">10.5/xyz</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle></PubmedArticleSet>"""


def test_parse_arxiv():
    (p,) = S.parse_arxiv(ARXIV_XML)
    assert p.title == "Attention for Protein Folding"
    assert p.year == 2024 and p.authors == ["Ann Lee", "Bo Chen"] and p.doi == "10.1234/abc"


def test_parse_pubmed():
    (p,) = S.parse_pubmed(PUBMED_XML)
    assert p.title == "Deep learning for protein design"
    assert p.year == 2023 and p.abstract == "Part one. Part two." and p.doi == "10.5/xyz"
    assert p.url == "https://pubmed.ncbi.nlm.nih.gov/123/"


def test_parse_openalex_rebuilds_abstract():
    data = {"results": [{"title": "T", "publication_year": 2025, "cited_by_count": 7,
                         "doi": "https://doi.org/10.9/q", "id": "W1",
                         "abstract_inverted_index": {"hello": [0], "world": [1]},
                         "authorships": [{"author": {"display_name": "A B"}}],
                         "primary_location": {"source": None}}]}
    (p,) = S.parse_openalex(data)
    assert p.abstract == "hello world" and p.doi == "10.9/q" and p.year == 2025 and p.venue is None


def test_parse_semantic_scholar_and_crossref_and_core():
    (s2,) = S.parse_semantic_scholar({"data": [{"paperId": "x", "title": "S", "year": 2022,
                                                "citationCount": 3, "externalIds": {"DOI": "10/1"},
                                                "authors": [{"name": "N"}]}]})
    assert s2.doi == "10/1" and s2.citations == 3
    (cr,) = S.parse_crossref({"message": {"items": [{"title": ["C"], "DOI": "10/2",
                                                     "issued": {"date-parts": [[2021, 5]]},
                                                     "author": [{"given": "G", "family": "F"}]}]}})
    assert cr.year == 2021 and cr.authors == ["G F"] and cr.url == "https://doi.org/10/2"
    (core,) = S.parse_core({"results": [{"id": 5, "title": "K", "yearPublished": 2020,
                                         "authors": [{"name": "Z"}]}]})
    assert core.url == "https://core.ac.uk/works/5"


def test_core_requires_key(monkeypatch):
    monkeypatch.delenv("CORE_API_KEY", raising=False)
    try:
        S.search_core("x")
    except S.SourceUnavailable:
        pass
    else:
        raise AssertionError("expected SourceUnavailable")


def test_openalex_sends_api_key_when_set(monkeypatch):
    from research_agent import sources
    seen = {}

    class Resp:
        def json(self):
            return {"results": []}

    def fake_get(url, *, params, **kw):
        seen.update(params)
        return Resp()

    monkeypatch.setattr(sources, "_get", fake_get)
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")
    sources.search_openalex("graph neural networks", 5)
    assert seen["api_key"] == "test-key"
    monkeypatch.delenv("OPENALEX_API_KEY")
    seen.clear()
    sources.search_openalex("graph neural networks", 5)
    assert "api_key" not in seen
