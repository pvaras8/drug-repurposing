"""Tests for persistent Boltz MSA preparation and YAML reuse."""

from pathlib import Path

import yaml

from repurposing_pipeline.boltz_msa import apply_msas, prepare_msa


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
