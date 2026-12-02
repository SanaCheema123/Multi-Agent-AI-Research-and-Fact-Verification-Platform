import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

from diagnostics.fact_verification.phase8.hybrid import (
    REVIEW, coverage, decide_with_safeguards, finalize, hybrid_case, preserve_unresolved_review,
)


def row(label, votes, pairs=(), forwards=2, text="A result."):
    return {"prediction": label, "opposing": bool(pairs), "opposing_pairs": list(pairs), "forwards": forwards,
            "reuse_count": 0, "evidence": [
                {"id": str(i), "doc_id": 1, "original_indices": [i], "scored_indices": [i],
                 "original_full_passage": text, "threshold_vote": vote}
                for i, vote in enumerate(votes)
            ]}


def test_focus_cannot_erase_distinct_same_document_opposition():
    raw = row("REFUTED", ["SUPPORTED", "REFUTED"], [{"supported": "0", "refuted": "1"}])
    focused = row("SUPPORTED", ["SUPPORTED", "SUPPORTED"])
    result = finalize({"full": raw, "normalized_context_dedup": focused})
    assert result["prediction"] == "REFUTED" and result["final_verdict"] == REVIEW
    assert result["source_opposing_votes"][0]["kind"] == "distinct_source_sentences_scope_unknown"
    assert result["same_source_vote_flips"] == [{"doc_id": 1, "id": "1"}]


def test_representation_disagreement_is_not_called_source_conflict():
    result = finalize({"full": row("NEI", ["NEI"]), "normalized_full": row("SUPPORTED", ["SUPPORTED"])})
    assert result["final_verdict"] == REVIEW and not result["opposing"]
    assert finalize({"full": row("NEI", ["NEI"])})["final_verdict"] == "NEI"


def test_selective_hybrid_keeps_baseline_and_never_partially_scores_a_view():
    baseline = row("NEI", ["NEI"] * 3, forwards=3)
    checked = []

    def predict(case, name, cache):
        checked.append(name)
        return baseline

    result = hybrid_case({"passages": [0, 1, 2]}, "selective_hybrid", predict, started=0, time_now=lambda: 1,
                         score=lambda *_: None, probe_cutoff=.9)
    assert checked == ["full", "normalized_full"]
    assert result["additional_forwards"] == 3 and result["forwards"] == 6
    assert result["skipped_representations"] == ["normalized_context_dedup"]
    assert len(result["evidence"]) == 3


def test_adequacy_probe_only_routes_to_review_and_counts_toward_budget():
    baseline = row("SUPPORTED", ["SUPPORTED"], forwards=1, text="The outcome was not reported.")
    seen = []

    def score(premise, hypothesis, key):
        seen.append((premise, hypothesis, key))
        return {"probabilities": {"entailment": .95, "neutral": .03, "contradiction": .02}}

    result = hybrid_case({"hypothesis": "The claim.", "passages": [0]}, "selective_hybrid",
                         lambda *_: baseline, started=0, time_now=lambda: 1, score=score, probe_cutoff=.9)
    assert len(seen) == 1 and result["additional_forwards"] == 3
    assert result["final_verdict"] == REVIEW and result["prediction"] == "SUPPORTED"


def test_review_is_not_correct_or_finalized_nei():
    stats = coverage([{"gold": "NEI", "final_verdict": REVIEW},
                      {"gold": "NEI", "final_verdict": "NEI"}])
    assert stats["accuracy_among_finalized"] == 1
    assert stats["finalized_verdict_accuracy_all_cases"] == stats["finalized_coverage"] == .5
    assert stats["finalized_nei_recall_all_gold_nei"] == .5


def test_finalized_pairing_records_a_review_as_a_regression_from_a_correct_answer():
    from diagnostics.fact_verification.phase8.hybrid import finalized_pairs

    prior = {"id": "control", "gold": "NEI", "final_verdict": "NEI"}
    outcomes = finalized_pairs({
        "full": {"controls": [prior]}, "hybrid": {"controls": [{**prior, "final_verdict": REVIEW}]}
    })
    assert outcomes["hybrid"]["controls"] == {
        "improved": [], "regressed": ["control"], "new_reviews": ["control"], "reviews_resolved": [],
    }



def test_r13_baseline_conflict_cannot_be_lost_by_any_representation():
    source_pair = {"supported": "R13-0", "refuted": "R13-1", "experimental_scope": "comparable"}
    full = {"prediction": "REFUTED", "final_verdict": REVIEW, "review_required": True,
            "opposing": True, "opposing_pairs": [source_pair], "source_opposing_votes": [source_pair],
            "unresolved_review": True}
    # full, normalized_full, normalized_context_dedup, hybrid, selective_hybrid
    results = [
        {"prediction": "REFUTED", "final_verdict": REVIEW, "review_required": True,
         "opposing": True, "opposing_pairs": [source_pair]},
        {"prediction": "REFUTED", "final_verdict": REVIEW, "review_required": True,
         "opposing": True, "opposing_pairs": [source_pair]},
        {"prediction": "SUPPORTED", "final_verdict": "SUPPORTED", "review_required": False,
         "opposing": False, "opposing_pairs": []},
        {"prediction": "REFUTED", "final_verdict": REVIEW, "review_required": True,
         "opposing": True, "opposing_pairs": [source_pair]},
        {"prediction": "REFUTED", "final_verdict": REVIEW, "review_required": True,
         "opposing": True, "opposing_pairs": [source_pair]},
    ]
    for result in results:
        preserve_unresolved_review(result, full)
        assert result["unresolved_review"] and result["review_required"]
        assert result["final_verdict"] == REVIEW
        assert result["opposing"] and source_pair in result["opposing_pairs"]


def test_hybrid_representation_disagreement_cases_remain_review_not_source_conflict():
    for case_id, focused in (("2:0", "SUPPORTED"), ("64:15", "REFUTED")):
        views = {"full": row("NEI", ["NEI"]), "normalized_full": row("NEI", ["NEI"]),
                 "normalized_context_dedup": row(focused, [focused])}
        result = finalize(views)
        assert result["final_verdict"] == REVIEW, case_id
        assert result["representation_disagreement"] and not result["opposing"], case_id


def test_phase8_control_fixtures_retain_expected_boundary_cases():
    controls = {item["id"]: item for item in json.loads(
        (Path(__file__).with_name("controls.json")).read_text(encoding="utf-8"))["cases"]}
    assert controls["H01"]["gold"] == "SUPPORTED"
    assert "0.005 g per day" in controls["H01"]["claim"]
    assert "5 mg/d" in " ".join(controls["H01"]["sentences"])
    assert controls["H06"]["gold"] == "REFUTED"
    assert "once weekly" in controls["H06"]["claim"]
    assert "5 mg/d" in controls["H06"]["sentences"][1]
    assert controls["H07"]["gold"] == "NEI"
    assert "mortality" in controls["H07"]["claim"].lower()
    assert "Mortality was not measured." in controls["H07"]["sentences"]
    assert controls["H10"]["gold"] == "NEI"
    assert "Drug C" in controls["H10"]["claim"]
    assert "drug A" in " ".join(controls["H10"]["sentences"])


def test_r01_dedup_fixture_remains_single_supported_source_passage():
    archive = Path(__file__).with_name("phase8_colab_evaluation.zip")
    with ZipFile(archive) as package:
        cases = json.loads(package.read("data/robustness.json"))["cases"]
    r01 = next(item for item in cases if item["id"] == "R01")
    assert r01["gold"] == "SUPPORTED" and len(r01["passages"]) == 1
    assert r01["passages"][0]["indices"] == [0, 1, 2]



def production_decider():
    """Load the experiment package's unchanged production verdict aggregator."""
    archive = Path(__file__).with_name("phase8_colab_evaluation_safety_audit.zip")
    with ZipFile(archive) as package:
        source = package.read("production_nli.py")
    module = ModuleType("phase8_production_nli")
    sys.modules[module.__name__] = module
    exec(compile(source, "production_nli.py", "exec"), module.__dict__)
    return module.decide_verdict


def evidence(evidence_id, premise, scores):
    return {"id": evidence_id, "doc_id": 1, "premise": premise,
            "original_scored_input": premise, "original_full_passage": premise,
            "probabilities": scores, "threshold_vote": "NEI"}


def audit_decide(claim, items):
    settings = SimpleNamespace(support_threshold=0.4, refute_threshold=0.9)
    return decide_with_safeguards(claim, items, production_decider(), settings)


def test_case_2_0_weak_support_and_competing_contradiction_routes_to_review():
    items = [evidence("2:0", "RESULTS showed abnormal PrP prevalence of 493 per million in UK.",
                      {"entailment": 0.524, "neutral": 0.026, "contradiction": 0.449})]
    raw, prediction, audit = audit_decide("1 in 5 million in UK have abnormal PrP positivity.", items)
    assert raw == prediction == "SUPPORTED"
    result = finalize({"full": {"prediction": prediction, "evidence": items, "opposing": False,
                                 "opposing_pairs": [], **audit}})
    assert result["final_verdict"] == REVIEW
    assert result["ambiguous_evidence_scores"] and not result["opposing"]


def test_case_64_15_off_topic_contradiction_is_excluded():
    items = [evidence("64:15", "Expression levels of many microRNAs change during C. elegans aging.",
                      {"entailment": 0.0, "neutral": 0.006, "contradiction": 0.994})]
    raw, prediction, audit = audit_decide("ATM and Rad3 related protein have no role in sensing DNA damage.", items)
    assert raw == "REFUTED" and prediction == "NEI"
    assert audit["excluded_evidence"] == [{"id": "64:15", "reason": "no_shared_claim_topic_terms"}]


def test_h07_compound_claim_is_not_supported_when_a_component_is_unmeasured():
    premise = "At 3 years drug A reduced hip fractures. Mortality was not measured."
    items = [evidence("H07-0", premise,
                      {"entailment": 0.94, "neutral": 0.04, "contradiction": 0.02})]
    raw, prediction, audit = audit_decide("Drug A reduced hip fractures and mortality at three years.", items)
    assert raw == "SUPPORTED" and prediction == "NEI"
    assert audit["compound_claim_gap"]["unreported_claim_terms"] == ["mortality"]


def test_h10_named_drug_mismatch_cannot_refute_the_claimed_drug():
    premise = "At 3 years, Drug A reduced hip fractures by 30%."
    items = [evidence("H10-0", premise,
                      {"entailment": 0.01, "neutral": 0.03, "contradiction": 0.96})]
    raw, prediction, audit = audit_decide("Drug C reduced hip fractures by 30% at 3 years.", items)
    assert raw == "REFUTED" and prediction == "NEI"
    assert audit["excluded_evidence"] == [{"id": "H10-0", "reason": "named_drug_mismatch"}]


def test_relevance_and_ambiguity_safeguards_keep_clear_positive_verdicts():
    supporting = [evidence("support", "Drug A reduced hip fractures by 30% at 3 years.",
                           {"entailment": 0.91, "neutral": 0.06, "contradiction": 0.03})]
    refuting = [evidence("refute", "Drug A did not reduce hip fractures at 3 years.",
                         {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95})]
    claim = "Drug A reduced hip fractures at 3 years."
    _, supported, support_audit = audit_decide(claim, supporting)
    _, refuted, refute_audit = audit_decide(claim, refuting)
    assert supported == "SUPPORTED" and not support_audit["ambiguous_evidence_scores"]
    assert refuted == "REFUTED" and not refute_audit["excluded_evidence"]
