import csv
import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_boltz_corrected.py"
SPEC = importlib.util.spec_from_file_location("compare_boltz_corrected", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(MODULE)


def _write(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_comparison_exports_deltas_metrics_ranks_and_protocol_count(tmp_path: Path) -> None:
    old = tmp_path / "old.csv"
    new = tmp_path / "new.csv"
    output = tmp_path / "comparison.csv"
    summary = tmp_path / "summary.json"
    _write(old, ["rank", "molecule_id", MODULE.OLD_AFFINITY, MODULE.OLD_PROBABILITY], [
        {"rank": 1, "molecule_id": "a", MODULE.OLD_AFFINITY: -2, MODULE.OLD_PROBABILITY: .8},
        {"rank": 2, "molecule_id": "b", MODULE.OLD_AFFINITY: -1, MODULE.OLD_PROBABILITY: .6},
    ])
    _write(new, ["molecule_id", MODULE.NEW_AFFINITY, MODULE.NEW_PROBABILITY,
                 "boltz_status", "boltz_error", "passes_usual_protocol",
                 "final_score", "final_rank"], [
        {"molecule_id": "a", MODULE.NEW_AFFINITY: -1.5, MODULE.NEW_PROBABILITY: .7,
         "boltz_status": "completed", "passes_usual_protocol": True,
         "final_score": 5.25, "final_rank": 2},
        {"molecule_id": "b", MODULE.NEW_AFFINITY: -2, MODULE.NEW_PROBABILITY: .9,
         "boltz_status": "completed", "passes_usual_protocol": True,
         "final_score": 7.2, "final_rank": 1},
    ])

    result = MODULE.compare(old, new, output, summary)
    assert result["molecules_still_passing_usual_protocol"] == 2
    assert result["affinity_pred_value"]["n"] == 2
    assert result["affinity_probability_binary"]["n"] == 2
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["affinity_difference_new_minus_old"]) == .5
    assert float(rows[0]["rank_change_new_minus_old"]) == 1
    assert json.loads(summary.read_text())["completed_corrected_predictions"] == 2


def test_comparison_keeps_failed_prediction(tmp_path: Path) -> None:
    old = tmp_path / "old.csv"
    new = tmp_path / "new.csv"
    output = tmp_path / "comparison.csv"
    summary = tmp_path / "summary.json"
    _write(old, ["rank", "molecule_id", MODULE.OLD_AFFINITY, MODULE.OLD_PROBABILITY], [
        {"rank": 1, "molecule_id": "a", MODULE.OLD_AFFINITY: -2, MODULE.OLD_PROBABILITY: .8},
    ])
    _write(new, ["molecule_id", MODULE.NEW_AFFINITY, MODULE.NEW_PROBABILITY,
                 "boltz_status", "boltz_error", "passes_usual_protocol",
                 "final_score", "final_rank"], [
        {"molecule_id": "a", "boltz_status": "failed", "boltz_error": "boom",
         "passes_usual_protocol": False},
    ])
    result = MODULE.compare(old, new, output, summary)
    assert result["affinity_pred_value"]["n"] == 0
    assert result["molecules_still_passing_usual_protocol"] == 0
    assert "boom" in output.read_text()
