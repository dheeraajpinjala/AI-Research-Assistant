from research_agent import grounding as G

STORE = {
    "a": {"ref": "P1", "title": "Flexible docking with a multitrack iterative transformer",
          "authors": ["Lee-Shin Chu"], "year": 2024, "abstract": "Docking reaches 0.96 success."},
    "b": {"ref": "P2", "title": "Quantizing protein language models", "authors": ["Peng"],
          "abstract": "We study post-training quantization."},
}

DRAFT = """# Review

Chu et al. built a multitrack iterative transformer [P1]. It reaches 0.96 success [P1]. Peng et al. used 8-bit quantization of 250 layers [P2].

| Claim | Papers |
|---|---|
| Quantization uses 400 bits [P2] | P2 |
"""


class FakeModel:
    """Stands in for a chat model: returns a fixed structured result."""
    def __init__(self, result):
        self.result, self.calls = result, []

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, messages):
        self.calls.append(messages[-1].content)
        return self.result


def test_paper_text_includes_title_and_authors():
    text = G.paper_text(STORE["a"])
    assert "multitrack" in text and "Chu" in text and "0.96" in text


def test_missing_numbers_uses_title_and_abstract():
    claims = G.extract_claims(DRAFT)
    by_ref = G.papers_by_ref(STORE)
    assert G.missing_numbers(claims[1], by_ref) == []          # 0.96 is in the abstract
    assert G.missing_numbers(claims[2], by_ref) == ["250"]     # 250 is nowhere


def test_fix_unsupported_rewrites_flagged_sentences():
    grader = FakeModel(G.ClaimVerdicts(verdicts=[
        G.ClaimVerdict(id=1, verdict="supported", reason="title"),
        G.ClaimVerdict(id=2, verdict="supported", reason="abstract"),
        G.ClaimVerdict(id=3, verdict="partly", reason="no 8-bit"),
        G.ClaimVerdict(id=4, verdict="supported", reason="ok"),
    ]))
    fixer = FakeModel(G.SentenceFixes(fixes=[
        G.SentenceFix(id=3, replacement="Peng et al. studied post-training quantization [P2]."),
    ]))
    fixed, report = G.fix_unsupported(DRAFT, STORE, grader=grader, fixer=fixer)
    assert "Peng et al. studied post-training quantization [P2]." in fixed
    assert "8-bit" not in fixed
    # the table row's 400 isn't in P2, so the number check flags it even though the judge said supported
    assert report["claims"] == 4 and report["flagged"] == 2 and report["fixed"] == 1
    assert "Problem: no 8-bit; numbers not in the cited papers: 250" in fixer.calls[0]
    assert "Chu" in grader.calls[0]                                  # judge sees authors


def test_table_rows_are_whole_claims():
    claims = G.extract_claims(DRAFT)
    assert claims[-1].text == "| Quantization uses 400 bits [P2] | P2 |"
    assert claims[-1].in_table and not claims[0].in_table
    assert G.table_cells(claims[-1].text) == 2


def _table_fix(replacement):
    # without the Peng sentence the table row is claim 3
    grader = FakeModel(G.ClaimVerdicts(verdicts=[G.ClaimVerdict(id=3, verdict="not_supported", reason="no 400")]))
    fixer = FakeModel(G.SentenceFixes(fixes=[G.SentenceFix(id=3, replacement=replacement)]))
    draft = DRAFT.replace(" Peng et al. used 8-bit quantization of 250 layers [P2].", "")
    return draft, *G.fix_unsupported(draft, STORE, grader=grader, fixer=fixer)


def test_table_row_fix_keeps_cells():
    draft, fixed, report = _table_fix("| Quantization is studied [P2] | P2 |")
    assert "| Quantization is studied [P2] | P2 |" in fixed and "400" not in fixed
    assert "|---|---|" in fixed and report["table_rows_fixed"] == 1


def test_table_row_fix_with_wrong_cell_count_is_rejected():
    draft, fixed, report = _table_fix("| Quantization is studied [P2] |")
    assert fixed == draft and report["rejected"] == 1 and report["fixed"] == 0


def test_empty_table_row_fix_deletes_the_row():
    draft, fixed, report = _table_fix("")
    assert "400" not in fixed and "| Claim | Papers |\n|---|---|\n" in fixed
    assert report["deleted"] == 1


def test_fix_unsupported_deletes_empty_replacements():
    grader = FakeModel(G.ClaimVerdicts(verdicts=[G.ClaimVerdict(id=2, verdict="not_supported", reason="x")]))
    fixer = FakeModel(G.SentenceFixes(fixes=[G.SentenceFix(id=2, replacement="")]))
    fixed, report = G.fix_unsupported(DRAFT, STORE, grader=grader, fixer=fixer)
    assert "It reaches 0.96 success [P1]." not in fixed
    assert "transformer [P1]. Peng et al." in fixed
    assert report["deleted"] == 1


def test_fix_unsupported_makes_no_fix_call_when_all_supported():
    grader = FakeModel(G.ClaimVerdicts(verdicts=[G.ClaimVerdict(id=i, verdict="supported", reason="ok") for i in (1, 2, 3)]))
    fixer = FakeModel(None)
    draft = (DRAFT.replace(" Peng et al. used 8-bit quantization of 250 layers [P2].", "")
             .replace("uses 400 bits", "is studied"))
    fixed, report = G.fix_unsupported(draft, STORE, grader=grader, fixer=fixer)
    assert fixed == draft and fixer.calls == [] and report["flagged"] == 0


def test_check_claims_batches_large_lists(monkeypatch):
    monkeypatch.setitem(G.CLAIMS_PER_CALL, "groq", 2)
    monkeypatch.setitem(G.CLAIMS_PER_CALL, "anthropic", 2)
    claims = G.extract_claims(DRAFT)                       # 4 claims -> 2 calls
    grader = FakeModel(G.ClaimVerdicts(verdicts=[G.ClaimVerdict(id=i, verdict="supported", reason="ok") for i in range(1, 5)]))
    verdicts = G.check_claims(claims, G.papers_by_ref(STORE), grader)
    assert len(grader.calls) == 2 and sorted(verdicts) == [1, 2, 3, 4]


def test_sentence_statuses_cover_every_outcome():
    claims = G.extract_claims(DRAFT)            # 1 Chu, 2 reaches, 3 Peng, 4 table row
    verdicts = {1: G.ClaimVerdict(id=1, verdict="supported", reason="title"),
                3: G.ClaimVerdict(id=3, verdict="partly", reason="no 8-bit"),
                4: G.ClaimVerdict(id=4, verdict="not_supported", reason="no 400")}
    flagged = {3: "no 8-bit", 4: "no 400", 2: "numbers"}
    fixes = {3: "Peng et al. studied quantization [P2].", 2: ""}   # 3 rewritten, 2 deleted, 4 left
    final = G.apply_fixes(DRAFT, {c.id: c for c in claims}, fixes)
    out = G.sentence_statuses(final, claims, verdicts, flagged, fixes)
    assert [s["status"] for s in out] == ["supported", "revised", "not_supported"]
    assert out[1]["text"] == "Peng et al. studied quantization [P2]." and "8-bit" in out[1]["original"]
    assert G.status_counts(out) == {"supported": 1, "revised": 1, "partly": 0, "not_supported": 1, "unchecked": 0}


def test_fix_unsupported_reports_sentences():
    grader = FakeModel(G.ClaimVerdicts(verdicts=[G.ClaimVerdict(id=i, verdict="supported", reason="ok") for i in (1, 2)]))
    fixer = FakeModel(G.SentenceFixes(fixes=[]))
    fixed, report = G.fix_unsupported(DRAFT, STORE, grader=grader, fixer=fixer)
    statuses = [s["status"] for s in report["sentences"]]
    # 3 has 250 (not in P2) and no verdict -> partly; 4 has 400 -> partly
    assert statuses == ["supported", "supported", "partly", "partly"]
