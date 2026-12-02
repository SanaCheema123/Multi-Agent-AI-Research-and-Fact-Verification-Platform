"""Offline preparation and trainer preflight checks."""

import json
from pathlib import Path

import pytest

from diagnostics.fact_verification.phase4 import prepare_dataset as prep
from diagnostics.fact_verification.phase4 import train_colab

HERE = Path(__file__).resolve().parent


def test_label_ids_follow_checkpoint_order():
    assert prep.LABELS == {"entailment": 0, "neutral": 1, "contradiction": 2}
    assert prep.ANNOTATIONS == {"SUPPORT": "entailment", "CONTRADICT": "contradiction"}


def test_multi_sentence_premise_keeps_source_order():
    claim = {"id": 7, "claim": "The treatment reduced pain.",
             "evidence": {"1": [{"label": "SUPPORT", "sentences": [2, 0]}]}}
    corpus = {1: {"abstract": ["The treatment was administered.", "Background.", "Pain fell."]}}
    [entry] = list(prep.annotated_sets(claim, corpus))
    doc, coords, label = entry
    pair = prep.make_pair(claim, corpus, doc, coords, label, "scifact_annotated_evidence_set")
    assert pair["premise"] == "The treatment was administered. Pain fell."
    assert pair["hypothesis"] == claim["claim"]
    assert pair["sentence_indices"] == [0, 2]


@pytest.mark.parametrize("coordinates", [[], [1], [-1], [True], [0, 0]])
def test_invalid_evidence_coordinates_fail(coordinates):
    row = {"id": 1, "evidence": {"1": [{"label": "SUPPORT", "sentences": coordinates}]}}
    with pytest.raises(ValueError, match="coordinates"):
        list(prep.annotated_sets(row, {1: {"abstract": ["Evidence."]}}))


def test_no_evidence_is_not_an_annotation_and_bad_doc_fails():
    assert list(prep.annotated_sets({"id": 1, "evidence": {}}, {})) == []
    with pytest.raises(ValueError, match="Unknown document"):
        list(prep.annotated_sets({"id": 1, "evidence": {"42": []}}, {}))


def test_normalized_duplicate_claims_are_grouped():
    rows = [{"id": 1, "claim": "The effect increased."}, {"id": 2, "claim": "THE EFFECT increased !"},
            {"id": 3, "claim": "Ocean temperature fell."}]
    groups, pairs = prep.claim_groups(rows)
    assert groups[0] == groups[1] != groups[2]
    assert any(pair["ids"] == [1, 2] for pair in pairs)


def test_preparation_is_reproducible_and_weak_negatives_are_constrained():
    names = ["apple", "radish", "fern", "willow", "date", "vine", "elm", "lentil",
             "onion", "teak", "turnip", "potato", "pear", "leek", "basil"]
    rows = [{"id": i, "claim": f"{name} changed under stress.", "evidence": (
        {str(i): [{"label": "SUPPORT" if i < 5 else "CONTRADICT", "sentences": [0]}]} if i < 10 else {}
    )} for i, name in enumerate(names)]
    corpus = {i: {"title": "Control", "abstract": [f"{name} was measured."]}
              for i, name in enumerate(names)}
    corpus.update({i: {"title": "Astronomy", "abstract": [f"Star cluster {i} was catalogued."]}
                   for i in range(20, 30)})
    result = prep.prepare(rows, corpus)
    assert result == prep.prepare(list(rows), dict(corpus))
    pairs, queue, splits, _, _ = result
    assert {pair["split"] for pair in pairs} == {"train", "validation"}
    weak = [pair for pair in pairs if pair["origin"] == "weak_unrelated_negative"]
    assert weak and all(pair["claim_id"] >= 10 and pair["doc_id"] >= 10 for pair in weak)
    assert len({pair["doc_id"] for pair in weak}) == len(weak)
    assert all(item["label"] is None for item in queue)
    assert all(pair["split"] == splits[pair["claim_id"]] for pair in pairs)


def test_prepared_manifest_integrity_and_split_schema():
    _, datasets = train_colab.load_prepared(HERE / "prepared")
    assert not ({row["claim_id"] for row in datasets["train"]} &
                {row["claim_id"] for row in datasets["validation"]})
    keys = [(prep.norm(row["hypothesis"]), prep.norm(row["premise"]))
            for rows in datasets.values() for row in rows]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("override", [{"max_length": 1024}, {"gradient_accumulation": 0},
                                      {"revision": "main"}, {"learning_rate": 0}])
def test_invalid_training_config_is_rejected(override):
    cfg = json.loads((HERE / "training_config.json").read_text(encoding="utf-8"))
    train_colab.validate_config(cfg)
    with pytest.raises(ValueError):
        train_colab.validate_config({**cfg, **override})
