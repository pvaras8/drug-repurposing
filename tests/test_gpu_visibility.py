import pytest
import json
from pathlib import Path

from run_docking import _resolve_boltz_max_molecules, _resolve_gpu_ids


def test_bundled_configuration_requests_four_gpus() -> None:
    config = json.loads((Path(__file__).parents[1] / "config" / "vina.json").read_text())
    assert config["boltz_num_gpus"] == 4
    assert config["boltz_gpu_ids"] == [0, 1, 2, 3]
    assert config["boltz_max_molecules"] is None


@pytest.mark.parametrize(
    ("config", "cli_limit", "expected"),
    [({}, None, None), ({"boltz_max_molecules": None}, None, None),
     ({"boltz_max_molecules": 125}, None, 125), ({}, 80, 80)],
)
def test_optional_boltz_limit_resolution(config, cli_limit, expected) -> None:
    assert _resolve_boltz_max_molecules(config, cli_limit) == expected


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "invalid"])
def test_invalid_boltz_limits_are_rejected(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        _resolve_boltz_max_molecules({"boltz_max_molecules": value}, None)


def test_scheduler_visibility_maps_logical_to_allocated_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    assert _resolve_gpu_ids([0, 1], enabled=True) == [3, 7]


@pytest.mark.parametrize(
    ("visible", "expected"),
    [("5", [5]), ("5,6", [5, 6]), ("5,6,7", [5, 6, 7]), ("5,6,7,8", [5, 6, 7, 8])],
)
def test_four_gpu_default_is_clipped_to_authorized_allocation(
    monkeypatch, visible: str, expected: list[int],
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert _resolve_gpu_ids([0, 1, 2, 3], enabled=True) == expected


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_explicit_one_to_four_gpu_requests_are_supported(monkeypatch, count: int) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert _resolve_gpu_ids(list(range(count)), enabled=True) == list(range(4, 4 + count))


def test_configured_logical_ids_cannot_escape_scheduler_allocation(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match="none of the configured"):
        _resolve_gpu_ids([1], enabled=True)


def test_cpu_only_run_accepts_empty_scheduler_visibility(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _resolve_gpu_ids([0], enabled=False) == []


def test_gpu_workflow_rejects_empty_scheduler_visibility(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="exposes no GPUs"):
        _resolve_gpu_ids([0, 1, 2, 3], enabled=True)
