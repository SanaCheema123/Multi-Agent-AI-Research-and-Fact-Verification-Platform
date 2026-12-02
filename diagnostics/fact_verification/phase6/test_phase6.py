from diagnostics.fact_verification.phase3.scope import Field
from diagnostics.fact_verification.phase6.assembly import assemble, conflict_diagnostic
from src.report.markdown import render_report
from src.schemas import ClaimResult, ReportState

import pytest
from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_context_preserves_source_sentence_identity_and_scientific_qualifiers():
    sentences = ["Participants were postmenopausal women with osteoporosis.",
                 "Treatment did not decrease fractures by 41% at 5 mg/day.",
                 "Another arm was enrolled."]
    claim = "In postmenopausal women, treatment did not decrease fractures by 41% at 5 mg/day."
    full = assemble(claim, 91, sentences, [1, 2, 1], lambda text: len(text) < 150, context=True)
    bounded = assemble(claim, 91, sentences, [1, 2], lambda text: len(text) < 75, context=True)
    assert full.text == " ".join(sentences[:2])
    assert [ref.index for ref in full.sentences] == [0, 1]
    assert all(ref.doc_id == 91 for ref in full.sentences)
    assert bounded.text == sentences[1]
    assert conflict_diagnostic(full, bounded, {}, {}) == "shared source sentence"


def test_scope_diagnostic_preserves_comparable_same_document_conflict():
    left = assemble("Fractures decreased on drug A.", 1, ["Fractures decreased on drug A at 5 mg."], [0], bool)
    right = assemble("Fractures increased on drug A.", 2, ["Fractures increased on drug A at 10 mg."], [0], bool)
    assert conflict_diagnostic(left, right, {}, {}) == "unknown"
    assert conflict_diagnostic(left, right, {"dosage": Field("5 mg", "5 mg", incompatible_with=frozenset({"10 mg"}))},
                               {"dosage": Field("10 mg", "10 mg")}) == "non_comparable"
    same_doc = assemble("Fractures increased on drug A.", 1,
                        [left.text, "Fractures increased on drug A at 5 mg."], [1], bool)
    assert conflict_diagnostic(left, same_doc, {}, {}) == "unknown"
    sentences = ["Drug A versus placebo lowered fracture risk in adults at one year.",
                 "Drug A versus placebo increased fracture risk in adults at one year."]
    scope = {key: Field(span, span) for key, span in {
        "population": "adults", "intervention": "Drug A", "comparator": "placebo",
        "outcome": "fracture risk", "timeframe": "one year",
    }.items()}
    same_doc_left = assemble(sentences[0], 2, sentences, [0], bool)
    same_doc_right = assemble(sentences[1], 2, sentences, [1], bool)
    assert conflict_diagnostic(same_doc_left, same_doc_right, scope, scope) == "comparable"


@pytest.mark.parametrize(("facet", "first", "second"), [
    ("population", "adults", "children"),
    ("intervention", "risedronate", "alendronate"),
    ("outcome", "vertebral fractures", "hip fractures"),
    ("timeframe", "one year", "three years"),
])
def test_scope_mismatch_requires_grounded_metadata(facet, first, second):
    left = assemble(first, 1, [first], [0], bool)
    right = assemble(second, 1, [first, second], [1], bool)
    left_scope = {facet: Field(first, first, incompatible_with=frozenset({second}))}
    assert conflict_diagnostic(left, right, left_scope, {facet: Field(second, second)}) == "non_comparable"
    assert conflict_diagnostic(left, right, left_scope, {facet: Field(second, "missing span")}) == "unknown"


def test_evaluated_conflict_is_counted_once_with_raw_refuted_verdict(monkeypatch):
    claim = ClaimResult(claim_id="c1", claim_text="An evaluated claim.", verdict="REFUTED",
                        unresolved_evidence=True, evidence=[], nli_scores={}, confidence=.954,
                        nli_model_name="local")
    state = ReportState(question="Q", claims=[claim.claim_text], off_topic_claims=["Excluded."], results=[claim])
    counts = state.verification_counts
    assert counts["Extracted claims"] == 2 and counts["Evaluated claims"] == 1
    assert counts["Unresolved conflict"] == 1 and counts["Unverified"] == counts["REFUTED"] == 0
    report = render_report(state)
    assert "The pipeline evaluated 1 claim(s)." in report
    assert "Displayed result: Unresolved conflict" in report
    assert "Raw NLI verdict: REFUTED" in report
    assert "Verified finding:" not in report
    from app import data_loaders

    monkeypatch.setattr(data_loaders, "startup_checks", lambda: data_loaders.Readiness("gemini", None))
    root = Path(__file__).resolve().parents[3]
    ui = AppTest.from_file(str(root / "app/app.py")).run()
    ui.session_state["report_state"] = state.model_copy(update={"report_markdown": report})
    ui.run()
    assert not ui.exception
    assert any("Extracted claims: 2" in item.value and "Evaluated claims: 1" in item.value for item in ui.caption)
    assert next(item.value for item in ui.metric if item.label == "Unresolved conflict") == "1"
    assert any("Raw NLI verdict: REFUTED" in item.value for item in ui.warning)
    assert any(item.proto.label == "Download Markdown" for item in ui.get("download_button"))
