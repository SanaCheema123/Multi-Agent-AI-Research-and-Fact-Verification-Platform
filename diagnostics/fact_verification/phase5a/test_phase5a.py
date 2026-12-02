"""Scientific review and package regression checks."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from diagnostics.fact_verification.phase5a.annotations import records, save
from diagnostics.fact_verification.phase5a.build_configuration_b import build, eligible_reviews, overlap_exclusions
from diagnostics.fact_verification.phase5a.package_colab import SOURCES, validate_package
from diagnostics.fact_verification.phase5a.prepare_review import HERE, PREPARED, sha


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def annotation(reviewer, role="reviewer", label="NEI"):
    return {"sample_id": "sample", "reviewer_id": reviewer, "role": role, "label": label,
            "relevant": True, "reasons": ["Missing outcome"], "rationale": "Synthetic test fixture.",
            "human_attestation": True, "updated_utc": "2026-01-01T00:00:00+00:00"}


def test_queue_matches_unlabeled_source_and_prioritizes_initial_batch():
    queue = read(HERE / "review_queue.json")["items"]
    source = [json.loads(line) for line in (PREPARED / "review_queue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(queue) == len({item["id"] for item in queue}) == len(source) == 362
    assert {item["id"] for item in queue} == {
        f"Q-{item['claim_id']}-{item['doc_id']}-" + "-".join(map(str, item["sentence_indices"])) for item in source
    }
    assert sum(item["batch"] == "initial" for item in queue) == 80
    assert all("label" not in item and item["status"] == "awaiting_human_review" for item in queue)


def test_annotation_persistence_edit_and_queue_isolation(tmp_path):
    db = tmp_path / "review.sqlite3"
    save(db, "one", annotation("a"), {"sample"})
    save(db, "one", annotation("a", label="AMBIGUOUS / NEEDS REVIEW"), {"sample"})
    save(db, "one", annotation("b"), {"sample"})
    assert len(records(db, "one")) == 2
    assert records(db, "one")[0]["label"] == "AMBIGUOUS / NEEDS REVIEW"
    assert records(db, "two") == []


@pytest.mark.parametrize("override", [{"label": "neutral"}, {"human_attestation": False}, {"reviewer_id": " "},
                                      {"sample_id": "unknown"}, {"relevant": "yes"}, {"reasons": ["bad"]}])
def test_invalid_annotations_are_rejected(tmp_path, override):
    with pytest.raises(ValueError):
        save(tmp_path / "review.sqlite3", "one", {**annotation("a"), **override}, {"sample"})


def test_b_requires_distinct_reviewers_and_adjudication():
    candidates = {"sample": {}}
    reviews = [annotation("a"), annotation("b"), annotation("c", "adjudicator")]
    assert not eligible_reviews({"queue_sha256": "one", "annotations": reviews[:2]}, "one", candidates)
    assert eligible_reviews({"queue_sha256": "one", "annotations": reviews}, "one", candidates)["sample"][
        "reviewer_ids"] == ["a", "b"]
    with pytest.raises(ValueError, match="Duplicate"):
        eligible_reviews({"queue_sha256": "one", "annotations": reviews + reviews[:1]}, "one", candidates)
    with pytest.raises(ValueError, match="queue revision"):
        eligible_reviews({"queue_sha256": "old", "annotations": reviews}, "one", candidates)


def test_b_honors_claim_split_and_excludes_weak_and_confirmed_duplicates():
    sample = {"claim_id": 1, "source_split": "validation", "claim": "A claim", "evidence": "An abstract",
              "doc_id": 11, "sentence_indices": [0]}
    base = {"train": [{"claim_id": 2, "split": "train", "origin": "weak_unrelated_negative"}], "validation": []}
    review = {"r": {"adjudicator_id": "fixture"}}
    result = build(base, {"r": sample}, review, set(), {"train": {2}, "validation": {1}})
    assert not result["train"] and result["validation"][0]["claim_id"] == 1
    assert not build(base, {"r": sample}, review, {1}, {"train": {2}, "validation": {1}})["validation"]
    with pytest.raises(ValueError, match="claim group split"):
        build(base, {"r": sample}, review, set(), {"train": {1, 2}, "validation": set()})


def test_overlap_requires_human_confirmation_for_semantic_exclusion():
    report = {"exact_train_ids_to_exclude_in_B": [1], "review_queue": [{"id": "overlap", "train_id": 2}]}
    data = {"id": "overlap", "reviewer_id": "fixture", "rationale": "Synthetic test fixture.",
            "human_attestation": True}
    assert overlap_exclusions(report, [{**data, "relation": "shared_topic"}]) == {1}
    assert overlap_exclusions(report, [{**data, "relation": "semantic_duplicate"}]) == {1, 2}


def test_colab_package_has_only_verified_allowlisted_inputs():
    archive = HERE / "configuration_a_colab.zip"
    manifest = validate_package(archive)
    assert set(manifest["files"]) == set(SOURCES)
    with ZipFile(archive) as bundle:
        assert all(".env" not in name and "checkpoint" not in name for name in bundle.namelist())
    for split in ("train", "validation"):
        path = PREPARED / f"{split}.jsonl"
        assert manifest["files"][f"prepared/{path.name}"] == sha(path)


def test_archive_rejects_extra_secret_entry(tmp_path):
    path = tmp_path / "invalid.zip"
    with ZipFile(HERE / "configuration_a_colab.zip") as source, ZipFile(path, "w") as target:
        for name in source.namelist():
            target.writestr(name, source.read(name))
        target.writestr(".env", "synthetic fixture")
    with pytest.raises(ValueError, match="unexpected"):
        validate_package(path)
