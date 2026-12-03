import csv
from pathlib import Path

import pytest

from repurposing_pipeline.io import (
    save_checkpoint,
    validate_run_compatibility,
    write_selected_candidates,
)
from repurposing_pipeline.pipeline import _merge_input_metadata


def test_selected_candidates_preserves_rank_and_empty_header(tmp_path: Path) -> None:
    rows = [
        {"molecule_id": "b", "smiles": "CC", "status": "completed", "final_score": 1.0, "final_rank": 2, "vina_score": -7.0},
        {"molecule_id": "a", "smiles": "C", "status": "completed", "final_score": 2.0, "final_rank": 1, "vina_score": -8.0},
        {"molecule_id": "x", "smiles": "N", "status": "filtered", "final_score": None, "final_rank": None},
    ]
    path = write_selected_candidates(rows, tmp_path / "selected.csv")
    with path.open() as handle:
        selected = list(csv.DictReader(handle))
    assert [row["molecule_id"] for row in selected] == ["a", "b"]

    empty = write_selected_candidates(rows[2:], tmp_path / "empty.csv")
    with empty.open() as handle:
        reader = csv.DictReader(handle)
        assert "final_rank" in (reader.fieldnames or [])
        assert list(reader) == []


def test_metadata_is_preserved_and_cannot_overwrite_science() -> None:
    merged = _merge_input_metadata(
        {"molecule_id": "CAS-1", "smiles": "CC", "vina_score": -8.0, "status": "completed"},
        {"molecule_id": "CAS-1", "smiles": "CC", "vina_score": "999", "status": "source", "provider": "enamine", "catalog_id": "Z1"},
    )
    assert merged["vina_score"] == -8.0
    assert merged["input__vina_score"] == "999"
    assert merged["input__status"] == "source"
    assert merged["provider"] == "enamine"
    assert merged["catalog_id"] == "Z1"


def test_checkpoint_compatibility_reuses_identical_and_rejects_changes(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    manifest = {"input": "abc", "pocket": [1, 2, 3]}
    validate_run_compatibility(checkpoints, manifest)
    validate_run_compatibility(checkpoints, manifest)
    with pytest.raises(RuntimeError, match="mismatch"):
        validate_run_compatibility(checkpoints, {"input": "changed", "pocket": [1, 2, 3]})


def test_historical_checkpoint_without_manifest_is_not_reused(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    checkpoint = save_checkpoint(checkpoints, "vina", {"by_molecule": {"a": {}}})
    original_bytes = checkpoint.read_bytes()
    with pytest.raises(RuntimeError, match="Historical checkpoints"):
        validate_run_compatibility(checkpoints, {"input": "abc"})
    assert checkpoint.read_bytes() == original_bytes
    assert not (checkpoints / "experiment_manifest.json").exists()
