"""Tests for persistent Boltz MSA preparation and YAML reuse."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from repurposing_pipeline import boltz_msa
from repurposing_pipeline.boltz_msa import (
    apply_msas,
    msa_cache_key,
    prepare_msa,
    subprocess_msa_fetcher,
)


SEQ_A = "ACDEFGHIK"
SEQ_B = "MNPQRSTVWY"


def _fetch_counter(calls: list[str]):
    def fetch(sequence: str, prefix: Path, server_url: str) -> str:
        calls.append(sequence)
        return f">101\n{sequence}\n>hit\n{sequence[:-1]}-\n"

    return fetch


def test_one_request_for_one_hundred_ligands_and_all_gpu_yamls_share_msa(tmp_path: Path) -> None:
    calls: list[str] = []
    prepared = prepare_msa(SEQ_A, tmp_path / "cache", "auto", fetcher=_fetch_counter(calls))
    assert prepared is not None
    template = {"sequences": [{"protein": {"id": "A", "sequence": SEQ_A, "msa": "empty"}},
                              {"ligand": {"id": "L", "smiles": "C"}}]}
    yaml_paths = []
    for gpu in range(4):
        for ligand in range(gpu, 100, 4):
            payload = yaml.safe_load(yaml.safe_dump(template))
            apply_msas(payload, {SEQ_A: prepared.path})
            payload["sequences"][1]["ligand"]["smiles"] = "C" * (ligand % 3 + 1)
            path = tmp_path / f"gpu_{gpu}_{ligand}.yaml"
            path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            yaml_paths.append(path)

    assert calls == [SEQ_A]
    assert len(yaml_paths) == 100
    assert {yaml.safe_load(path.read_text())["sequences"][0]["protein"]["msa"]
            for path in yaml_paths} == {str(prepared.path)}


def test_second_run_reuses_cache_and_different_sequence_gets_own_msa(tmp_path: Path) -> None:
    calls: list[str] = []
    fetch = _fetch_counter(calls)
    first = prepare_msa(SEQ_A, tmp_path, "auto", fetcher=fetch)
    second = prepare_msa(SEQ_A, tmp_path, "auto", fetcher=fetch)
    other = prepare_msa(SEQ_B, tmp_path, "auto", fetcher=fetch)

    assert calls == [SEQ_A, SEQ_B]
    assert first is not None and second is not None and other is not None
    assert first.path == second.path
    assert second.source == "reused"
    assert other.path != first.path


def test_empty_and_local_modes_are_independent(tmp_path: Path) -> None:
    calls: list[str] = []
    assert prepare_msa(SEQ_A, tmp_path / "cache", "empty", fetcher=_fetch_counter(calls)) is None
    local = tmp_path / "provided.a3m"
    local.write_text(f">query\n{SEQ_A}\n", encoding="utf-8")
    prepared = prepare_msa(SEQ_A, tmp_path / "cache", "local", local_path=local,
                           fetcher=_fetch_counter(calls))
    assert prepared is not None and prepared.path == local.resolve()
    assert calls == []


def test_invalid_local_msa_is_not_silently_replaced(tmp_path: Path) -> None:
    local = tmp_path / "wrong.a3m"
    local.write_text(f">query\n{SEQ_B}\n", encoding="utf-8")
    try:
        prepare_msa(SEQ_A, tmp_path / "cache", "local", local_path=local)
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("A mismatched local MSA must fail")


def test_empty_cache_fetches_in_boltz_conda_env_without_root_module_shadowing(
    tmp_path: Path, monkeypatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "boltz").mkdir(parents=True)
    (repo / "src" / "boltz" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "boltz.py").write_text("raise AssertionError('shadowed')", encoding="utf-8")
    monkeypatch.setattr(boltz_msa.shutil, "which", lambda name: "/opt/conda/bin/conda")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        Path(command[-1]).write_text(f">query\n{SEQ_A}\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(boltz_msa.subprocess, "run", fake_run)
    fetcher = subprocess_msa_fetcher(repo, "boltz2", None)
    prepared = prepare_msa(SEQ_A, tmp_path / "cache", "auto", fetcher=fetcher)

    assert prepared is not None and prepared.source == "downloaded"
    command, options = calls[0]
    assert command[:5] == ["/opt/conda/bin/conda", "run", "-n", "boltz2", "python"]
    assert options["cwd"] == str(tmp_path / "cache")
    assert options["env"]["PYTHONPATH"].split(":")[0] == str(repo / "src")


def test_existing_cache_never_starts_fetch_environment(tmp_path: Path) -> None:
    calls: list[str] = []
    first = prepare_msa(SEQ_A, tmp_path, "auto", fetcher=_fetch_counter(calls))

    def must_not_run(*_args):
        raise AssertionError("existing cache should be reused")

    second = prepare_msa(SEQ_A, tmp_path, "auto", fetcher=must_not_run)
    assert first is not None and second is not None
    assert calls == [SEQ_A]
    assert second.source == "reused"


def test_failed_empty_cache_download_can_resume_safely(tmp_path: Path) -> None:
    attempts = 0

    def flaky(sequence: str, prefix: Path, server_url: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary MSA service failure")
        return f">query\n{sequence}\n"

    with pytest.raises(RuntimeError, match="temporary MSA service failure"):
        prepare_msa(SEQ_A, tmp_path, "auto", fetcher=flaky)
    key = msa_cache_key(SEQ_A)
    assert not (tmp_path / f"{key}.lock").exists()
    assert not (tmp_path / f"{key}.a3m").exists()
    assert not (tmp_path / f"{key}.json").exists()

    resumed = prepare_msa(SEQ_A, tmp_path, "auto", fetcher=flaky)
    assert resumed is not None and resumed.source == "downloaded"
    assert attempts == 2
