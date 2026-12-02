"""Test NLI label handling without downloading a checkpoint."""

from types import SimpleNamespace

import pytest

from src.verification.nli import label_indices


def test_label_indices_follow_swapped_model_config() -> None:
    config = SimpleNamespace(id2label={0: " CONTRADICT ", 1: "Entailment", 2: "NEUTRAL"})

    assert label_indices(config.id2label) == {
        "contradiction": 0,
        "entailment": 1,
        "neutral": 2,
    }


def test_label_indices_reject_generic_labels() -> None:
    with pytest.raises(ValueError, match="config.id2label"):
        label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
