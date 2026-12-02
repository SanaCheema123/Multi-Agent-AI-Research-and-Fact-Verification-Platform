"""Check grid search against a small three-class score fixture."""

from eval.tune_thresholds import tune_grid
from src.config import Settings
from src.schemas import Verdict


def test_grid_selects_thresholds_that_separate_all_three_classes() -> None:
    scored: list[tuple[Verdict, dict[str, dict[str, float]]]] = [
        ("SUPPORTED", {"s": {"entailment": 0.65, "contradiction": 0.15}}),
        ("REFUTED", {"r": {"entailment": 0.20, "contradiction": 0.55}}),
        ("NEI", {"n": {"entailment": 0.45, "contradiction": 0.35}}),
    ]
    assert tune_grid(scored, Settings(), grid=(0.4, 0.5, 0.6)) == (0.6, 0.5, 1.0)
