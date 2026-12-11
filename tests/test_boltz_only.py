import argparse
import csv
from pathlib import Path

import pytest
import yaml

import run_boltz_only


def _template(path: Path) -> Path:
    path.write_text(yaml.safe_dump({
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE", "msa": "empty"}},
            {"ligand": {"id": "L", "smiles": "C"}},
        ],
        "constraints": [{"pocket": {
            "binder": "L", "contacts": [["A", 1]], "max_distance": 6, "force": True,
        }}],
        "properties": [{"affinity": {"binder": "L"}}],
    }), encoding="utf-8")
    return path


def _args(tmp_path: Path, input_csv: Path, template: Path) -> argparse.Namespace:
    return argparse.Namespace(
        input_csv=input_csv,
        template=template,
        runs_root=tmp_path / "runs",
        run_id="direct_001",
        boltz_conda_env="boltz2",
        msa_mode="auto",
        msa_cache_dir=tmp_path / "msa",
        msa_path=None,
        msa_server_url="https://api.colabfold.com",
        num_gpus=2,
        gpu_ids=None,
        min_gpu_memory_mb=0,
        receptor_pdbqt=None,
        pocket_center=None,
        pocket_radius=8.0,
        validate_only=False,
    )


def test_direct_run_exports_all_rows_and_resumes(tmp_path: Path, monkeypatch) -> None:
    input_csv = tmp_path / "molecules.csv"
    input_csv.write_text("SMILES,molecule_id\nCC,original\nCCC,\n", encoding="utf-8")
    template = _template(tmp_path / "template.yaml")
    calls = []

    def fake_boltz(**kwargs):
        calls.append(kwargs["molecules"])
        returned = {}
        if any(molecule_id == "original" for molecule_id, _ in kwargs["molecules"]):
            returned["original"] = {
                "boltz_status": "completed",
                "boltz_affinity_pred_value": -1.0,
                "boltz_affinity_probability_binary": 0.8,
            }
        for molecule_id, _ in kwargs["molecules"]:
            if molecule_id != "original":
                returned[molecule_id] = {"boltz_status": "failed", "error": "test failure"}
        return returned

    monkeypatch.setattr(run_boltz_only, "resolve_gpu_ids", lambda *_: [0, 1])
    monkeypatch.setattr(run_boltz_only, "run_boltz_parallel", fake_boltz)
    args = _args(tmp_path, input_csv, template)
    output = run_boltz_only.run(args)

    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 2
    assert rows[0]["molecule_id"] == "original"
    assert rows[0]["passes_usual_protocol"] == "True"
    assert rows[0]["final_rank"] == "1"
    assert rows[1]["molecule_id"] == "row_00002"
    assert rows[1]["boltz_status"] == "failed"
    assert rows[1]["boltz_error"] == "test failure"

    # Completed results are retained; only failed molecules are retried.
    run_boltz_only.run(args)
    assert calls[1] == [("row_00002", "CCC")]


def test_existing_run_rejects_changed_input(tmp_path: Path, monkeypatch) -> None:
    input_csv = tmp_path / "molecules.csv"
    input_csv.write_text("smiles\nCC\n", encoding="utf-8")
    template = _template(tmp_path / "template.yaml")
    monkeypatch.setattr(run_boltz_only, "resolve_gpu_ids", lambda *_: [0])
    monkeypatch.setattr(
        run_boltz_only,
        "run_boltz_parallel",
        lambda **_: {"row_00001": {"boltz_status": "failed", "error": "x"}},
    )
    args = _args(tmp_path, input_csv, template)
    run_boltz_only.run(args)
    input_csv.write_text("smiles\nCCC\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="compatibility mismatch"):
        run_boltz_only.run(args)


def test_template_requires_matching_affinity_binder(tmp_path: Path) -> None:
    template = _template(tmp_path / "template.yaml")
    data = yaml.safe_load(template.read_text())
    data["properties"][0]["affinity"]["binder"] = "OTHER"
    template.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="affinity property"):
        run_boltz_only.validate_template(template, None, None, 8.0)


def test_protocol_output_keeps_nonpassing_completed_rows() -> None:
    rows = run_boltz_only._output_rows(
        [{"molecule_id": "weak", "smiles": "CC"}],
        {"weak": {
            "boltz_status": "completed",
            "boltz_affinity_pred_value": 0.2,
            "boltz_affinity_probability_binary": 0.9,
        }},
    )
    assert len(rows) == 1
    assert rows[0]["boltz_status"] == "completed"
    assert rows[0]["passes_usual_protocol"] is False
    assert rows[0]["final_score"] == ""
    assert rows[0]["final_rank"] == ""


def test_5aan_validation_accepts_corrected_and_rejects_legacy_numbering(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    receptor = root / "pdbs" / "5AAN_receptor_prepared.pdbqt"
    corrected = root / "examples" / "5AAN_affinity_corrected.yaml"
    summary = run_boltz_only.validate_template(
        corrected, receptor, (-6.574, -11.344, 19.492), 8.0,
    )
    assert [item["yaml_position"] for item in summary["validated_contact_mapping"]] == [
        181, 182, 183, 180, 98, 90, 177, 178, 91, 179, 89,
    ]

    legacy = tmp_path / "legacy.yaml"
    data = yaml.safe_load(corrected.read_text())
    data["constraints"][0]["pocket"]["contacts"] = [
        ["A", value] for value in [183, 184, 185, 182, 100, 92, 179, 180, 93, 181, 91]
    ]
    legacy.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        run_boltz_only.validate_template(
            legacy, receptor, (-6.574, -11.344, 19.492), 8.0,
        )
