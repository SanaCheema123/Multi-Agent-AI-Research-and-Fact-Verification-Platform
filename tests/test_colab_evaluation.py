"""Regression tests for the imported Configuration A research evidence."""

import hashlib
import json
from pathlib import Path

import pytest

from app.experiments import load_experiment
from eval.import_colab_evaluation import FILES, import_archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "config-a-evaluation-artifacts.zip"
EXPERIMENTS = ROOT / "results" / "experiments"


def test_import_is_reproducible_and_preserves_originals(tmp_path):
    destination = tmp_path / "experiments"
    import_archive(ARCHIVE, destination)
    audit = json.loads((destination / "import-audit.json").read_bytes())
    assert audit["archive_sha256"] == hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert audit["files"].keys() == FILES
    for name, record in audit["files"].items():
        raw = (destination / name).read_bytes()
        assert record == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    for file in destination.rglob("*"):
        if file.is_file():
            assert file.read_bytes() == (EXPERIMENTS / file.relative_to(destination)).read_bytes()
    with pytest.raises(FileExistsError):
        import_archive(ARCHIVE, destination)


@pytest.mark.parametrize("key,n,accuracy,f1,nei_recall", [
    ("internal-pretrained", 260, .5462, .5696, None),
    ("internal-fine_tuned", 260, .9115, .9119, None),
    ("external_gold-pretrained", 338, .4645, .6331, None),
    ("external_gold-fine_tuned", 338, .9142, .9135, None),
    ("non_shared_gold-pretrained", 139, .4173, .5918, None),
    ("non_shared_gold-fine_tuned", 139, .9281, .9287, None),
    ("strict_gold-pretrained", 138, .4130, .5877, None),
    ("strict_gold-fine_tuned", 138, .9275, .9277, None),
    ("retrieved-pretrained", 298, .5738, .5610, .6545),
    ("retrieved-fine_tuned", 298, .6107, .5951, .4182),
    ("retrieved-fusion", 298, .5872, .5776, .6909),
])
def test_config_a_metrics(key, n, accuracy, f1, nei_recall):
    run = load_experiment(EXPERIMENTS / f"{key}.experiment.json").data
    assert run["n"] == n
    assert run["accuracy"] == pytest.approx(accuracy, abs=.00005)
    assert run["macro_f1"] == pytest.approx(f1, abs=.00005)
    if key.startswith("internal"):
        assert run["status"] == "Metrics recomputed from recorded confusion matrix"
    else:
        assert run["status"] == "Metrics recomputed from predictions"
    if nei_recall is not None:
        assert run["classes"][run["labels"].index("NEI")]["recall"] == pytest.approx(nei_recall, abs=.00005)
        assert run["hit_at_5"] == 151 / 188
        assert run["mrr_at_5"] == pytest.approx(.6476, abs=.00005)


def test_training_curves_have_only_recorded_points():
    run = load_experiment(EXPERIMENTS / "internal-fine_tuned.experiment.json").data
    epochs = run["epochs"]
    assert sum(row["train_loss"] is not None for row in epochs) == 25
    assert [row["epoch"] for row in epochs if row["validation_loss"] is not None] == [1, 2, 3, 4]
    assert [row["epoch"] for row in epochs if row["validation_accuracy"] is not None] == [1, 2, 3, 4]
    assert all(row["train_accuracy"] is None for row in epochs)
