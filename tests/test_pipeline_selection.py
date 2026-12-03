import pytest

from repurposing_pipeline.pipeline import _select_boltz_candidates, _selection_scores


def test_select_boltz_candidates_caps_negative_scores_to_best_70() -> None:
    scores = [(f"mol_{index:03d}", float(-index)) for index in range(1, 401)]

    selected, threshold = _select_boltz_candidates(scores, max_molecules=70)

    assert len(selected) == 70
    assert selected == {f"mol_{index:03d}" for index in range(331, 401)}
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


def test_partial_or_complete_svr_failure_never_mixes_scores() -> None:
    for predictions in ({"a": -6.0}, {}):
        with pytest.raises(RuntimeError, match="incomplete"):
            _selection_scores(_docked(), predictions, use_svr=True)


def test_explicit_svr_fallback_applies_to_entire_pool() -> None:
    docked = _docked()
    scores, method, missing = _selection_scores(
        docked, {"a": -6.0}, use_svr=True, fallback_to_vina=True,
    )
    assert method == "vina"
    assert missing == ["b"]
    assert scores == [("a", -8.0), ("b", -7.0)]
    assert {row["selection_score_method"] for row in docked.values()} == {"vina"}


def test_successful_svr_candidate_set_matches_legacy_overwrite_behavior() -> None:
    docked = _docked()
    predictions = {"a": -6.0, "b": -9.0}
    scores, _, _ = _selection_scores(docked, predictions, use_svr=True)
    corrected, _ = _select_boltz_candidates(scores, None, 0.5)
    legacy, _ = _select_boltz_candidates(list(predictions.items()), None, 0.5)
    assert corrected == legacy
