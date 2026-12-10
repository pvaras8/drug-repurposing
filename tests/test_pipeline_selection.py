import csv
import inspect
import math
from pathlib import Path

import pytest

from repurposing_pipeline.pipeline import (
    _select_boltz_candidates,
    _selection_scores,
    _write_svr_diagnostics,
    run_pipeline,
)


def test_select_boltz_candidates_caps_negative_scores_to_best_70() -> None:
    scores = [(f"mol_{index:03d}", float(-index)) for index in range(1, 401)]

    selected, threshold = _select_boltz_candidates(scores, max_molecules=70)

    assert len(selected) == 70
    assert selected == {f"mol_{index:03d}" for index in range(331, 401)}
    assert threshold == -300.25


def test_default_boltz_selection_has_no_molecule_limit() -> None:
    default = inspect.signature(run_pipeline).parameters["boltz_max_molecules"].default
    assert default is None
    scores = [(f"mol_{index:04d}", float(-index)) for index in range(1, 401)]

    selected, threshold = _select_boltz_candidates(scores, max_molecules=default)

    assert len(selected) == 100
    assert len(selected) > 70
    assert threshold == -300.25


def test_select_boltz_candidates_keeps_all_when_quartile_is_smaller_than_limit() -> None:
    scores = [(f"mol_{index}", float(-index)) for index in range(1, 9)]

    selected, threshold = _select_boltz_candidates(scores, max_molecules=70)

    assert selected == {"mol_7", "mol_8"}
    assert threshold == -6.25


def test_select_boltz_candidates_can_send_every_completed_molecule() -> None:
    scores = [(f"mol_{index}", float(-index)) for index in range(1, 9)]

    selected, threshold = _select_boltz_candidates(
        scores, max_molecules=None, quantile=1.0
    )

    assert selected == {f"mol_{index}" for index in range(1, 9)}
    assert threshold == -1.0


def _docked() -> dict[str, dict]:
    return {
        "a": {"docking_status": "completed", "vina_score": -8.0},
        "b": {"docking_status": "completed", "vina_score": -7.0},
    }


def test_vina_and_svr_scores_remain_independent() -> None:
    docked = _docked()
    scores, method, missing = _selection_scores(
        docked, {"a": -6.0, "b": -9.0}, use_svr=True,
    )
    assert method == "svr"
    assert missing == []
    assert scores == [("a", -6.0), ("b", -9.0)]
    assert docked["a"]["vina_score"] == -8.0
    assert docked["a"]["svr_score"] == -6.0
    assert docked["a"]["selection_score_method"] == "svr"


def test_vina_only_selection_uses_raw_vina() -> None:
    docked = _docked()
    scores, method, _ = _selection_scores(docked, None, use_svr=False)
    assert method == "vina"
    assert scores == [("a", -8.0), ("b", -7.0)]


def test_partial_svr_failure_uses_only_valid_svr_predictions() -> None:
    docked = _docked()
    scores, method, missing = _selection_scores(
        docked, {"a": -6.0}, use_svr=True,
    )
    assert method == "svr"
    assert missing == ["b"]
    assert scores == [("a", -6.0)]
    assert docked["a"]["svr_error"] == ""
    assert docked["b"]["vina_score"] == -7.0
    assert "selection_score" not in docked["b"]
    assert "selection_score_method" not in docked["b"]


def test_complete_svr_failure_stops_execution() -> None:
    with pytest.raises(RuntimeError, match="no valid finite predictions"):
        _selection_scores(_docked(), {}, use_svr=True)


def test_invalid_svr_scores_are_excluded_without_vina_substitution() -> None:
    docked = _docked()
    scores, method, missing = _selection_scores(
        docked, {"a": -6.0, "b": math.nan}, use_svr=True,
    )
    assert scores == [("a", -6.0)]
    assert method == "svr"
    assert missing == ["b"]
    assert docked["b"]["vina_score"] == -7.0
    assert "selection_score" not in docked["b"]


def test_quantile_is_calculated_over_valid_svr_population_only() -> None:
    docked = {
        name: {"docking_status": "completed", "vina_score": -20.0 - index}
        for index, name in enumerate(("a", "b", "c", "d", "failed"))
    }
    scores, _, missing = _selection_scores(
        docked, {"a": -1.0, "b": -2.0, "c": -3.0, "d": -4.0}, use_svr=True,
    )
    selected, threshold = _select_boltz_candidates(scores, None, 0.25)
    assert missing == ["failed"]
    assert selected == {"d"}
    assert threshold == -3.25
    assert "failed" not in selected


def test_svr_diagnostics_clear_success_errors_and_report_coverage(tmp_path: Path) -> None:
    docked = _docked()
    _selection_scores(docked, {"a": -6.0}, use_svr=True)
    path = tmp_path / "svr_diagnostics.csv"
    eligible, successful, excluded, coverage = _write_svr_diagnostics(docked, path)
    rows = {row["molecule_id"]: row for row in csv.DictReader(path.open())}
    assert (eligible, successful, excluded, coverage) == (2, 1, ["b"], 50.0)
    assert rows["a"]["svr_error"] == ""
    assert rows["b"]["svr_error"] == "SVR prediction missing or invalid"
    assert rows["b"]["vina_score"] == "-7.0"


def test_successful_svr_candidate_set_matches_legacy_overwrite_behavior() -> None:
    docked = _docked()
    predictions = {"a": -6.0, "b": -9.0}
    scores, _, _ = _selection_scores(docked, predictions, use_svr=True)
    corrected, _ = _select_boltz_candidates(scores, None, 0.5)
    legacy, _ = _select_boltz_candidates(list(predictions.items()), None, 0.5)
    assert corrected == legacy
