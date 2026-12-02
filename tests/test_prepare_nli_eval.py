import csv
import sys
from pathlib import Path

import pytest

from eval import prepare_nli_eval


def _set_up_generator(monkeypatch, tmp_path: Path, arguments: list[str]) -> None:
    claims = [
        {
            "id": 1,
            "claim": "Claim supported by the passage.",
            "evidence": {"10": [{"label": "SUPPORT", "sentences": [0]}]},
        },
        {
            "id": 2,
            "claim": "Claim contradicted by the passage.",
            "evidence": {"11": [{"label": "CONTRADICT", "sentences": [0]}]},
        },
    ]
    corpus = [
        {"doc_id": 10, "abstract": ["Supporting passage."]},
        {"doc_id": 11, "abstract": ["Contradicting passage."]},
    ]

    def fake_load_jsonl(path: Path):
        return claims if path.name == "claims_dev.jsonl" else corpus

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare_nli_eval, "load_jsonl", fake_load_jsonl)
    monkeypatch.setattr(prepare_nli_eval, "PER_CLASS", 1)
    monkeypatch.setattr(sys, "argv", ["prepare_nli_eval", *arguments])


def test_main_defaults_to_generated_scratch_output(monkeypatch, tmp_path: Path) -> None:
    _set_up_generator(monkeypatch, tmp_path, [])

    prepare_nli_eval.main()

    output_path = tmp_path / prepare_nli_eval.DEFAULT_OUTPUT_PATH
    with output_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    assert reader.fieldnames == prepare_nli_eval.CSV_FIELDS
    assert len(rows) == 2
    assert not (tmp_path / "data/scifact/processed/nli_eval_100.csv").exists()


def test_main_protects_existing_evaluation_input_without_overwrite(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    canonical_path = Path("data/scifact/processed/nli_eval_100.csv")
    protected_bytes = b"existing evaluation input"
    _set_up_generator(
        monkeypatch, tmp_path, ["--output", str(canonical_path)]
    )
    canonical_path.parent.mkdir(parents=True)
    canonical_path.write_bytes(protected_bytes)

    with pytest.raises(SystemExit) as error:
        prepare_nli_eval.main()

    assert error.value.code == 2
    assert "Use --overwrite to replace it." in capsys.readouterr().err
    assert canonical_path.read_bytes() == protected_bytes


def test_main_overwrites_only_with_explicit_flag(monkeypatch, tmp_path: Path) -> None:
    output_path = Path("data/scifact/processed/nli_eval_100.csv")
    _set_up_generator(
        monkeypatch, tmp_path,
        ["--output", str(output_path), "--overwrite"],
    )
    output_path.parent.mkdir(parents=True)
    output_path.write_text("old output", encoding="utf-8")

    prepare_nli_eval.main()

    with output_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    assert reader.fieldnames == prepare_nli_eval.CSV_FIELDS
    assert len(rows) == 2
