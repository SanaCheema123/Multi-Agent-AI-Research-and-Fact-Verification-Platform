from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np

from src.agents import graph
from src.config import Settings
from src.inference import InferenceRun, active_run
from src.report.markdown import render_report
from src.schemas import ClaimResult, ConflictAnalysis, Evidence, ReportState
from src.verification import contradiction, nli
from diagnostics.fact_verification.phase3.scope import Field, compare_scopes


def evidence(index, text):
    return Evidence(evidence_id=f"ev{index}", chunk_id=index, doc_id=index,
                    title="Fixture", sent_start=0, text=text, retrieval_score=.8)


def mixed_claim():
    left = evidence(1, "The six-week trial reported that the intervention increased the measured outcome.")
    right = evidence(2, "The six-week trial reported that the intervention did not increase the measured outcome.")
    extra = evidence(3, "The outcome remained unchanged during the six-week trial.")
    return ClaimResult(claim_id="claim_1", claim_text="The intervention increased the outcome.",
                       evidence=[left, right, extra], verdict="REFUTED", confidence=.98, nli_model_name="fixture",
                       nli_scores={left.evidence_id: {"entailment": .95, "contradiction": .02, "neutral": .03},
                                   right.evidence_id: {"entailment": .01, "contradiction": .98, "neutral": .01},
                                   extra.evidence_id: {"entailment": .01, "contradiction": .95, "neutral": .04}})


def test_same_claim_opposition_preserves_provenance_and_marks_scope_unknown(monkeypatch):
    monkeypatch.setattr(contradiction, "score_pair", Mock(return_value=nli.PairScores({}, {"contradiction": .97})))
    claim = mixed_claim()
    updates = graph._contradiction(ReportState(question="Q", results=[claim]), Settings())
    assert updates["results"][0].unresolved_evidence
    assert updates["results"][0].verdict == "REFUTED"
    conflict = updates["conflicts"][0]
    assert conflict.kind == "same_claim" and conflict.scope == "unknown"
    assert conflict.evidence_ids == ["ev1", "ev2"]
    report = render_report(ReportState(question="Q", **{k: updates[k] for k in ("results", "conflicts", "conflict_analysis")}))
    assert "Raw NLI verdict: REFUTED" in report and "- REFUTED: 0" in report
    assert "[Chunk 2](#report-evidence-2)" in report


def test_budget_is_deterministic_and_controls_stage_partial(monkeypatch):
    model = Mock(return_value=nli.PairScores({}, {"contradiction": .98}))
    monkeypatch.setattr(contradiction, "score_pair", model)
    initial = ReportState(question="Q", results=[mixed_claim()])
    update = graph._run_node(initial, name="contradiction", operation=graph._contradiction,
                             settings=Settings(contradiction_pair_budget=1))
    assert update["node_status"]["contradiction"] == "partial"
    assert update["conflict_analysis"].budget_skipped == 1
    assert update["conflicts"][0].evidence_ids == ["ev1", "ev2"]
    assert model.call_count == 2


def test_failed_pair_does_not_discard_later_comparison(monkeypatch):
    good = nli.PairScores({}, {"contradiction": .92})
    model = Mock(side_effect=[RuntimeError("unavailable"), good, good])
    monkeypatch.setattr(contradiction, "score_pair", model)
    analysis = ConflictAnalysis()
    conflicts = contradiction.detect_conflicts([mixed_claim()], analysis=analysis)
    assert (analysis.failed, analysis.scored) == (1, 1)
    assert conflicts[0].evidence_ids == ["ev1", "ev3"]


def test_scope_diagnostic_distinguishes_explicit_mismatch_from_unknown():
    left = {"outcome": Field("surface cracking", "surface cracking", incompatible_with=frozenset({"water absorption"}))}
    right = {"outcome": Field("water absorption", "water absorption")}
    assert compare_scopes(left, right, "surface cracking", "water absorption") == "non_comparable"
    assert compare_scopes(left, right, "surface cracking", "another property") == "unknown"


def test_exact_nli_scores_reused_only_in_same_run(monkeypatch):
    infer = Mock(return_value=nli.PairScores({}, {"entailment": .9}))
    monkeypatch.setattr(nli, "_infer_pair", infer)
    settings = Settings()
    for _ in range(2):
        run = InferenceRun()
        token = active_run.set(run)
        try:
            first = nli.score_pair("claim", "passage", settings=settings, evidence_id="left")
            first.probabilities["entailment"] = 0
            second = nli.score_pair("claim", "passage", settings=settings, evidence_id="right")
            assert second.probabilities["entailment"] == .9
            assert run.counts["nli_reused"] == 1
        finally:
            active_run.reset(token)
    assert infer.call_count == 2


def test_cross_claim_reuses_identical_directed_pairs(monkeypatch):
    claim = mixed_claim()
    other = claim.model_copy(update={"claim_id": "claim_2"})
    model = Mock(return_value=nli.PairScores({}, {"contradiction": .98}))
    monkeypatch.setattr(contradiction, "score_pair", model)
    monkeypatch.setattr(contradiction, "embed_texts", lambda *args, **kwargs: np.ones((2, 1)))
    analysis = ConflictAnalysis()
    contradiction.detect_conflicts([claim, other], analysis=analysis, settings=Settings(contradiction_pair_budget=12))
    assert analysis.scored == 10 and model.call_count == 6


def test_progress_reports_running_and_terminal_status_on_repeated_runs(monkeypatch):
    monkeypatch.setattr(graph, "load_benchmark_settings", Settings)
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: mixed_claim())
    monkeypatch.setattr(graph, "detect_conflicts", Mock(return_value=[]))
    for _ in range(2):
        progress = Mock()
        state = graph.run("A claim.", mode="claim", on_progress=progress)
        events = [call.args for call in progress.call_args_list]
        assert events.index(("verifier", "running")) < events.index(("verifier", "done"))
        assert ("contradiction", "done") in events
        assert state.results[0].unresolved_evidence
        assert active_run.get() is None


def test_streamlit_queues_other_sessions_on_one_worker(monkeypatch):
    from app.app import graph_runner

    first_started, release_first, queued = Event(), Event(), Event()
    entered = []

    def simulate(text, **kwargs):
        entered.append(text)
        if text == "first":
            first_started.set()
            assert release_first.wait(timeout=5)
        return ReportState(question=text)

    monkeypatch.setattr(graph, "run", simulate)
    runner = graph_runner.__wrapped__()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner, "first", "claim", Mock())
        try:
            assert first_started.wait(timeout=5)
            second = pool.submit(runner, "second", "claim",
                                 lambda node, status: queued.set() if status == "queued" else None)
            assert queued.wait(timeout=5)
            assert entered == ["first"]
        finally:
            release_first.set()
        assert first.result(timeout=5).question == "first"
        assert second.result(timeout=5).question == "second"
