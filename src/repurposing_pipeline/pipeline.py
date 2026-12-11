"""Main orchestration for the repurposing pipeline."""

from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import importlib.metadata
import logging
import math
import platform
from statistics import median
import subprocess
import sys
import time
from typing import Any

import yaml

from repurposing_pipeline.boltz_msa import (
    prepare_msa,
    protein_sequences,
    subprocess_msa_fetcher,
)
from repurposing_pipeline.io import (
    ensure_run_paths,
    content_sha256,
    load_checkpoint,
    read_input_csv,
    save_checkpoint,
    validate_run_compatibility,
    write_final_results,
    write_selected_candidates,
)
from repurposing_pipeline.ligand_prep import prepare_ligands
from repurposing_pipeline.ranking import apply_ranking
from repurposing_pipeline.wrappers.affinity_template_wrapper import build_affinity_template_from_pdb
from repurposing_pipeline.wrappers.boltz_wrapper import (
    run_boltz_parallel,
    run_boltz_with_existing_wrapper,
)
from repurposing_pipeline.wrappers.svr_affinity_wrapper import run_svr_affinity, validate_affinity_cfg
from repurposing_pipeline.wrappers.vina_wrapper import run_vina_parallel


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear percentile interpolation for q in [0,1]."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty values")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    frac = pos - lower
    return sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac


def _msa_checkpoint_tag(mode: str, server_url: str, local_path: Path | None,
                        template_text: str) -> str:
    """Fingerprint inputs that make Boltz predictions MSA-configuration-specific."""
    digest = hashlib.sha256()
    digest.update(f"{mode}|{server_url}|{template_text}".encode())
    if mode == "local" and local_path is not None:
        candidates = sorted(local_path.glob("*.a3m")) if local_path.is_dir() else [local_path]
        for candidate in candidates:
            digest.update(candidate.name.encode())
            digest.update(candidate.read_bytes())
    return digest.hexdigest()[:16]


def _select_boltz_candidates(
    completed_scores_with_id: list[tuple[str, float]],
    max_molecules: int | None,
    quantile: float = 0.25,
) -> tuple[set[str], float | None]:
    """Select lower-is-better scores up to ``quantile``, capped to the best."""
    if max_molecules is not None and max_molecules <= 0:
        raise ValueError("max_molecules must be greater than zero")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be greater than zero and at most one")
    if not completed_scores_with_id:
        return set(), None

    scores = [score for _, score in completed_scores_with_id]
    sorted_scores = sorted(scores)
    # Both supported selection methods use lower (more negative) values.
    quartile_threshold = _percentile(sorted_scores, quantile)
    favorable = [(molecule_id, score) for molecule_id, score in completed_scores_with_id
                 if score <= quartile_threshold]
    favorable.sort(key=lambda item: (item[1], item[0]))

    return {molecule_id for molecule_id, _ in (favorable[:max_molecules] if max_molecules is not None else favorable)}, quartile_threshold


def _selection_scores(
    vina_by_id: dict[str, dict[str, Any]],
    svr_scores: dict[str, float] | None,
    *,
    use_svr: bool,
) -> tuple[list[tuple[str, float]], str, list[str]]:
    """Set one homogeneous candidate-selection score pool.

    Vina and the configured SVR both report kcal/mol-like affinity/energy
    values in this workflow; lower (more negative) values are preferred.
    """
    completed = {
        molecule_id: item for molecule_id, item in vina_by_id.items()
        if item.get("docking_status") == "completed" and item.get("vina_score") is not None
    }
    missing: list[str] = []
    method = "vina"
    if use_svr:
        scores: dict[str, float] = {}
        for molecule_id, raw_score in (svr_scores or {}).items():
            if molecule_id not in completed:
                continue
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if math.isfinite(score):
                scores[molecule_id] = score
        for molecule_id, score in scores.items():
            completed[molecule_id]["svr_score"] = score
        missing = sorted(set(completed) - set(scores))
        for molecule_id, item in completed.items():
            if molecule_id in missing:
                item.pop("svr_score", None)
                item.pop("selection_score", None)
                item.pop("selection_score_method", None)
                item["svr_affinity_status"] = "failed"
                item["svr_error"] = "SVR prediction missing or invalid"
            else:
                item["svr_affinity_status"] = "completed"
                item["svr_error"] = ""
        if not scores:
            raise RuntimeError(
                "SVR produced no valid finite predictions for any eligible molecule; "
                "inspect svr_predictor.stdout.log, svr_predictor.stderr.log, and "
                "svr_diagnostics.csv"
            )
        method = "svr"
    selected_scores: list[tuple[str, float]] = []
    for molecule_id, item in completed.items():
        if method == "svr":
            if molecule_id in missing:
                continue
            score = float(scores[molecule_id])
        else:
            score = float(item["vina_score"])
        item["selection_score"] = score
        item["selection_score_method"] = method
        selected_scores.append((molecule_id, score))
    return selected_scores, method, missing


def _write_svr_diagnostics(
    vina_by_id: dict[str, dict[str, Any]], output_path: Path,
    *, failure: Exception | None = None,
) -> tuple[int, int, list[str], float]:
    """Write molecule-level SVR coverage without altering docking results."""
    eligible = {
        molecule_id: item for molecule_id, item in vina_by_id.items()
        if item.get("docking_status") == "completed" and item.get("vina_score") is not None
    }
    successful = [
        molecule_id for molecule_id, item in eligible.items()
        if item.get("svr_affinity_status") == "completed"
        and item.get("svr_score") is not None
        and math.isfinite(float(item["svr_score"]))
    ]
    excluded = sorted(set(eligible) - set(successful))
    coverage = (100.0 * len(successful) / len(eligible)) if eligible else 0.0
    systematic_error = f"Systematic SVR predictor failure: {failure}" if failure else ""
    rows = []
    for molecule_id, item in eligible.items():
        success = molecule_id in successful
        rows.append({
            "molecule_id": molecule_id,
            "svr_affinity_status": "completed" if success else "failed",
            "svr_error": "" if success else (
                item.get("svr_error") or systematic_error or "SVR prediction missing or invalid"
            ),
            "vina_score": item.get("vina_score", ""),
            "svr_score": item.get("svr_score", ""),
            "svr_eligible_count": len(eligible),
            "svr_success_count": len(successful),
            "svr_failure_count": len(excluded),
            "svr_coverage_percent": f"{coverage:.2f}",
        })
    fieldnames = [
        "molecule_id", "svr_affinity_status", "svr_error", "vina_score", "svr_score",
        "svr_eligible_count", "svr_success_count", "svr_failure_count",
        "svr_coverage_percent",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(eligible), len(successful), excluded, coverage


def _merge_input_metadata(
    computed: dict[str, Any], source: dict[str, Any],
) -> dict[str, Any]:
    """Preserve input metadata; prefix collisions so computed values always win."""
    internal = {"prepared_smiles_path", "ligand_prep_error", "ligand_prep_status"}
    computed_names = {
        "canonical_smiles", "docking_status", "vina_score", "vina_error",
        "svr_score", "svr_affinity_status", "svr_error", "selection_score",
        "selection_score_method", "boltz_status", "status", "error", "pIC50",
        "boltz_score", "final_score", "boltz_rank", "final_rank", "pass_to_boltz",
    }
    merged = dict(computed)
    for key, value in source.items():
        if key in internal or key == "canonical_smiles":
            continue
        if key in computed_names or key.startswith("boltz_") or key.endswith("_vina_score"):
            merged[f"input__{key}"] = value
        elif key not in merged:
            merged[key] = value
        elif merged[key] != value and key not in {"molecule_id", "smiles"}:
            merged[f"input__{key}"] = value
    return merged


def _software_identity() -> dict[str, Any]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for package in ("rdkit", "vina", "boltz"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    return {"versions": versions, "git_commit": commit, "platform": sys.platform}


def _experiment_identity(
    input_csv: Path,
    rows: list[dict[str, str]],
    receptor_path: Path | None,
    docking_setup: dict[str, Any] | None,
    scientific_config: dict[str, Any],
) -> dict[str, Any]:
    affinity = dict(scientific_config.get("affinity") or {})
    project_dir = Path(str(affinity.get("project_dir") or "."))
    def model_path(key: str) -> Path:
        candidate = Path(str(affinity[key]))
        return candidate if candidate.is_absolute() else project_dir / candidate

    model_files = {
        key: {
            "path": str(model_path(key)),
            "sha256": content_sha256(model_path(key)),
        }
        for key in ("svr_model", "svr_meta", "dimenet_model") if affinity.get(key)
    }
    receptor_files: dict[str, Any] = {}
    for key, value in {
        "receptor_pdbqt": receptor_path,
        "receptor_pdb": Path(str((docking_setup or {}).get("receptor_pdb", "")))
        if (docking_setup or {}).get("receptor_pdb") else None,
    }.items():
        receptor_files[key] = {
            "path": str(value) if value else None,
            "sha256": content_sha256(value),
        }
    return {
        "schema_version": 1,
        "input_csv": {"sha256": content_sha256(input_csv)},
        "molecules": [
            {"molecule_id": row["molecule_id"], "smiles": row["smiles"]} for row in rows
        ],
        "receptors": receptor_files,
        "docking_setup": docking_setup,
        "scientific_config": scientific_config,
        "model_files": model_files,
        "software": _software_identity(),
    }


def _build_run_logger(logs_dir: Path) -> logging.Logger:
    logger = logging.getLogger("repurposing_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    log_path = logs_dir / "run.log"
    handler = logging.FileHandler(log_path)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def _normalize_minmax(values: list[float]) -> list[float]:
    """Min-max normalize values into [0, 1]."""
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if vmax == vmin:
        return [1.0 for _ in values]
    scale = vmax - vmin
    return [(value - vmin) / scale for value in values]


def _write_multiplicative_ranking_csv(results: list[dict[str, Any]], output_path: Path) -> Path | None:
    """Write multiplicative ranking CSV based on normalized D, P and B metrics."""
    eligible_rows: list[dict[str, Any]] = []
    for row in results:
        if row.get("docking_status") != "completed":
            continue
        if row.get("boltz_status") != "completed":
            continue

        vina_score = row.get("vina_score")
        affinity_pred = row.get("boltz_affinity_pred_value")
        affinity_prob = row.get("boltz_affinity_probability_binary")
        if vina_score is None or affinity_pred is None or affinity_prob is None:
            continue

        try:
            docking_strength = -float(vina_score)
            pred_value = float(affinity_pred)
            binder_prob = float(affinity_prob)
        except (TypeError, ValueError):
            continue

        pchembl_kcal = (6.0 - pred_value) * 1.364
        enriched = dict(row)
        enriched["D_docking_strength"] = docking_strength
        enriched["P_pChEMBL_kcal"] = pchembl_kcal
        enriched["B_binder_probability"] = binder_prob
        eligible_rows.append(enriched)

    if not eligible_rows:
        return None

    d_norm = _normalize_minmax([float(row["D_docking_strength"]) for row in eligible_rows])
    p_norm = _normalize_minmax([float(row["P_pChEMBL_kcal"]) for row in eligible_rows])
    b_norm = _normalize_minmax([float(row["B_binder_probability"]) for row in eligible_rows])

    for idx, row in enumerate(eligible_rows):
        row["D_norm"] = d_norm[idx]
        row["P_norm"] = p_norm[idx]
        row["B_norm"] = b_norm[idx]
        row["multiplicative_score"] = row["D_norm"] * row["P_norm"] * row["B_norm"]

    eligible_rows.sort(key=lambda item: float(item["multiplicative_score"]), reverse=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "molecule_id",
        "drugbank_id",
        "smiles",
        "vina_score",
        "boltz_affinity_pred_value",
        "boltz_affinity_probability_binary",
        "D_docking_strength",
        "P_pChEMBL_kcal",
        "B_binder_probability",
        "D_norm",
        "P_norm",
        "B_norm",
        "multiplicative_score",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in eligible_rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    return output_path


def run_pipeline(
    input_csv: Path,
    receptor_path: Path | None,
    runs_root: Path,
    run_id: str,
    docking_setup: dict[str, Any] | None = None,
    run_vina: bool = True,
    vina_num_processors: int = -1,
    vina_cpu_per_job: int = 1,
    vina_exhaustiveness: int = 16,
    vina_n_poses: int = 10,
    vina_write_n_poses: int = 10,
    vina_energy_range: float = 3.0,
    vina_fallback_score: float = -1.0,
    vina_timeout_seconds: int = 300,
    vina_max_mw: float = 600.0,
    vina_sf_name: str = "vina",
    vina_embed_seed: int = 42,
    vina_seed: int = 12345,
    vina_save_every: int = 25,
    run_boltz: bool = False,
    boltz_max_molecules: int | None = None,
    boltz_vina_quantile: float = 0.25,
    targets: list[dict[str, Any]] | None = None,
    boltz_conda_env: str | None = None,
    boltz_python_executable: str | None = None,
    boltz_gpu_ids: list[int] | None = None,
    boltz_requested_num_gpus: int | None = None,
    boltz_min_gpu_memory_mb: int = 0,
    affinity_cfg: dict[str, Any] | None = None,
    boltz_msa_mode: str = "empty",
    boltz_msa_cache_dir: Path | None = None,
    boltz_msa_path: Path | None = None,
    boltz_msa_server_url: str = "https://api.colabfold.com",
) -> Path:
    """Execute the repurposing pipeline and write final_results.csv."""
    if targets:
        if not run_vina:
            raise ValueError("Multi-target protocol requires Vina docking")
        return _run_multitarget(input_csv, runs_root, run_id, targets, run_boltz, boltz_max_molecules, boltz_vina_quantile, boltz_conda_env, boltz_python_executable, boltz_gpu_ids or [0], boltz_requested_num_gpus, boltz_min_gpu_memory_mb, dict(num_processors=vina_num_processors, vina_cpu_per_job=vina_cpu_per_job, exhaustiveness=vina_exhaustiveness, n_poses=vina_n_poses, write_n_poses=vina_write_n_poses, energy_range=vina_energy_range, fallback_score=vina_fallback_score, timeout_seconds=vina_timeout_seconds, max_mw=vina_max_mw, sf_name=vina_sf_name, embed_seed=vina_embed_seed, vina_seed=vina_seed, save_every=vina_save_every), boltz_msa_mode, boltz_msa_cache_dir or (runs_root / ".boltz_msa_cache"), boltz_msa_path, boltz_msa_server_url)
    run_paths = ensure_run_paths(runs_root, run_id)
    rows = read_input_csv(input_csv)
    scientific_config = {
        "run_vina": run_vina,
        "vina": {
            "num_processors": vina_num_processors, "cpu_per_job": vina_cpu_per_job,
            "exhaustiveness": vina_exhaustiveness, "n_poses": vina_n_poses,
            "write_n_poses": vina_write_n_poses, "energy_range": vina_energy_range,
            "fallback_score": vina_fallback_score, "timeout_seconds": vina_timeout_seconds,
            "max_mw": vina_max_mw, "sf_name": vina_sf_name,
            "embed_seed": vina_embed_seed, "seed": vina_seed,
        },
        "affinity": affinity_cfg or {"enabled": False},
        "boltz": {
            "enabled": run_boltz, "max_molecules": boltz_max_molecules,
            "selection_quantile": boltz_vina_quantile, "gpu_ids": boltz_gpu_ids,
            "requested_num_gpus": boltz_requested_num_gpus,
            "min_gpu_memory_mb": boltz_min_gpu_memory_mb,
            "conda_env": boltz_conda_env, "python_executable": boltz_python_executable,
        },
        "msa": {
            "mode": boltz_msa_mode, "path": str(boltz_msa_path) if boltz_msa_path else None,
            "path_sha256": content_sha256(boltz_msa_path), "server_url": boltz_msa_server_url,
        },
    }
    validate_run_compatibility(
        run_paths.checkpoints,
        _experiment_identity(input_csv, rows, receptor_path, docking_setup, scientific_config),
    )
    logger = _build_run_logger(run_paths.logs)
    logger.info("Starting run_id=%s input_csv=%s", run_id, input_csv)
    logger.info("Loaded %s valid input rows", len(rows))
    if docking_setup is not None:
        save_checkpoint(run_paths.output, "docking_setup", docking_setup)
    logger.info(
        "Boltz GPU configuration requested=%s effective_count=%s effective_devices=%s",
        boltz_requested_num_gpus,
        len(boltz_gpu_ids or []),
        boltz_gpu_ids or [],
    )

    prep_checkpoint = load_checkpoint(run_paths.checkpoints, "ligand_prep")
    if prep_checkpoint:
        prepared_rows = prep_checkpoint.get("rows", [])
        logger.info("Loaded ligand prep checkpoint with %s rows", len(prepared_rows))
    else:
        prepared_rows = prepare_ligands(rows, run_paths.prepared)
        save_checkpoint(run_paths.checkpoints, "ligand_prep", {"rows": prepared_rows})
        logger.info("Ligand preparation completed")

    results: list[dict[str, Any]] = []

    vina_checkpoint = load_checkpoint(run_paths.checkpoints, "vina")
    vina_by_id: dict[str, Any] = vina_checkpoint.get("by_molecule", {}) if vina_checkpoint else {}
    if run_vina and receptor_path is not None and docking_setup is not None:
        pending_rows: list[dict[str, Any]] = []
        for row in prepared_rows:
            if row.get("ligand_prep_status") != "completed":
                continue
            if row["molecule_id"] in vina_by_id:
                continue
            pending_rows.append(row)

        if pending_rows:
            logger.info("Starting Vina docking for %s molecules", len(pending_rows))
            logger.info(
                "Vina settings workers=%s cpu_per_job=%s sf_name=%s save_every=%s",
                vina_num_processors,
                vina_cpu_per_job,
                vina_sf_name,
                vina_save_every,
            )
            logger.info(
                "Vina artifacts directories ligands=%s poses=%s",
                run_paths.vina_results / "ligands",
                run_paths.vina_results / "poses",
            )
            vina_results = run_vina_parallel(
                rows=pending_rows,
                receptor_pdbqt=receptor_path,
                center=tuple(float(x) for x in docking_setup["box_center"]),
                box_size=tuple(float(x) for x in docking_setup["box_size"]),
                vina_results_dir=run_paths.vina_results,
                num_processors=vina_num_processors,
                vina_cpu_per_job=vina_cpu_per_job,
                exhaustiveness=vina_exhaustiveness,
                n_poses=vina_n_poses,
                write_n_poses=vina_write_n_poses,
                energy_range=vina_energy_range,
                fallback_score=vina_fallback_score,
                timeout_seconds=vina_timeout_seconds,
                max_mw=vina_max_mw,
                sf_name=vina_sf_name,
                embed_seed=vina_embed_seed,
                vina_seed=vina_seed,
                save_every=vina_save_every,
                progress_csv_path=run_paths.output / "vina_results_partial.csv",
            )
            vina_by_id.update(vina_results)
            save_checkpoint(run_paths.checkpoints, "vina", {"by_molecule": vina_by_id})
            logger.info("Vina docking completed")
    elif run_vina and receptor_path is None:
        logger.info("Skipping Vina docking: receptor not provided")
    elif run_vina and docking_setup is None:
        logger.info("Skipping Vina docking: docking setup metadata missing")

    affinity_enabled = bool(affinity_cfg and affinity_cfg.get("enabled"))
    svr_scores: dict[str, float] | None = None
    svr_failure: Exception | None = None
    if affinity_enabled:
        protein_pdb = str((docking_setup or {}).get("receptor_pdb", "") or "")
        logger.info("Running SVR affinity prediction")
        svr_started = time.perf_counter()
        try:
            svr_scores = run_svr_affinity(
                vina_by_id=vina_by_id,
                affinity=affinity_cfg,
                output_dir=run_paths.output,
                protein_pdb=protein_pdb,
                num_workers=int(affinity_cfg.get("num_workers", vina_num_processors)),
            )
        except Exception as exc:
            svr_scores = {}
            svr_failure = exc
            logger.exception("SVR affinity prediction failed")
        svr_elapsed = time.perf_counter() - svr_started
        svr_rate = len(svr_scores) * 60.0 / svr_elapsed if svr_elapsed > 0 else 0.0
        logger.info(
            "SVR affinity prediction completed molecules=%s wall_seconds=%.3f molecules_per_minute=%.4f",
            len(svr_scores), svr_elapsed, svr_rate,
        )

    try:
        if svr_failure is not None:
            for item in vina_by_id.values():
                if item.get("docking_status") == "completed" and item.get("vina_score") is not None:
                    item["svr_affinity_status"] = "failed"
                    item["svr_error"] = f"Systematic SVR predictor failure: {svr_failure}"
            raise RuntimeError(f"SVR predictor process failed systematically: {svr_failure}") from svr_failure
        completed_scores_with_id, selection_method, missing_svr = _selection_scores(
            vina_by_id, svr_scores, use_svr=affinity_enabled,
        )
    except Exception:
        save_checkpoint(run_paths.checkpoints, "vina", {"by_molecule": vina_by_id})
        if affinity_enabled:
            _write_svr_diagnostics(
                vina_by_id, run_paths.output / "svr_diagnostics.csv", failure=svr_failure,
            )
        raise
    if affinity_enabled:
        eligible_count, success_count, missing_svr, svr_coverage = _write_svr_diagnostics(
            vina_by_id, run_paths.output / "svr_diagnostics.csv",
        )
        logger.info(
            "SVR coverage eligible=%s successful=%s failed=%s coverage=%.2f%%",
            eligible_count, success_count, len(missing_svr), svr_coverage,
        )
        if missing_svr:
            logger.warning("SVR-excluded molecule IDs: %s", ", ".join(missing_svr))
    completed_scores = [score for _, score in completed_scores_with_id]
    docking_median: float | None = median(completed_scores) if completed_scores else None
    quartile_threshold: float | None = None

    boltz_selected_ids: set[str] | None = None
    if completed_scores and docking_median is not None:
        boltz_selected_ids, quartile_threshold = _select_boltz_candidates(
            completed_scores_with_id,
            max_molecules=boltz_max_molecules,
            quantile=boltz_vina_quantile,
        )

    if boltz_selected_ids is not None and boltz_selected_ids:
        print(f"{selection_method.upper()} selection pool completed. Median score:", f"{docking_median:.4f}")
        print(
            f"Selected best {selection_method.upper()} molecules for Boltz: {len(boltz_selected_ids)} "
            f"(quantile {boltz_vina_quantile:g}, max {boltz_max_molecules})"
        )
        selected_rows = [
            row for row in prepared_rows if row["molecule_id"] in boltz_selected_ids
        ]
        selected_rows.sort(key=lambda row: (
            float(vina_by_id[row["molecule_id"]]["selection_score"]), row["molecule_id"]
        ))
        for row in selected_rows:
            mol_id = row["molecule_id"]
            score = float(vina_by_id[mol_id]["selection_score"])
            dbid = row.get("drugbank_id") or row.get("external_id") or ""
            label = f"{mol_id} ({dbid})" if dbid else mol_id
            print(f"  - {label}: selection_score={score:.4f} ({selection_method})")
    logger.info("Molecules entering Boltz-2: %s", len(boltz_selected_ids or set()))

    boltz_template_path: Path | None = None
    if run_boltz and boltz_selected_ids is not None and boltz_selected_ids:
        receptor_source: Path | None = None
        receptor_pdb_raw = (docking_setup or {}).get("receptor_pdb") if docking_setup else None
        if receptor_pdb_raw:
            candidate = Path(str(receptor_pdb_raw))
            if candidate.exists():
                receptor_source = candidate

        # Fallback: derive contacts/sequence from the receptor PDBQT if raw PDB is not provided.
        if receptor_source is None and receptor_path is not None and receptor_path.exists():
            receptor_source = receptor_path

        if receptor_source is not None:
            boltz_template_path = run_paths.root / "affinity_single.yaml"
            summary = build_affinity_template_from_pdb(
                pdb_path=receptor_source,
                output_yaml=boltz_template_path,
                center=tuple(float(x) for x in docking_setup["box_center"]),
                radius=8.0,
                chain_id="A",
            )
            print(
                "Boltz template overwritten:",
                str(boltz_template_path),
                f"(source={receptor_source.name}, contacts={summary['contacts_count']}, seq_len={summary['sequence_length']})",
            )
        else:
            print("WARNING: no receptor file available to rebuild affinity template; using existing template.")

    if run_vina:
        # When Vina is enabled, Boltz must only run for explicitly selected molecules.
        if boltz_selected_ids is None:
            boltz_selected_ids = set()
            print("WARNING: No Vina-selected molecules; Boltz stage will be skipped for all molecules.")
    elif quartile_threshold is not None:
        pass
    elif docking_median is not None:
        boltz_selected_ids = set()

    if run_vina and receptor_path is not None and docking_setup is not None:
        vina_csv_path = run_paths.output / "vina_results.csv"
        rows_for_csv: list[dict[str, Any]] = []
        for row in prepared_rows:
            mol_id = row["molecule_id"]
            docking = vina_by_id.get(mol_id, {})
            rows_for_csv.append(
                {
                    "molecule_id": mol_id,
                    "drugbank_id": row.get("drugbank_id") or row.get("external_id") or "",
                    "smiles": row.get("smiles", ""),
                    "vina_score": docking.get("vina_score", ""),
                    "svr_score": docking.get("svr_score", ""),
                    "selection_score": docking.get("selection_score", ""),
                    "selection_score_method": docking.get("selection_score_method", ""),
                    "docking_status": docking.get("docking_status", "missing"),
                    "vina_error": docking.get("vina_error", ""),
                    "vina_ligand_pdbqt": docking.get("vina_ligand_pdbqt", ""),
                    "vina_pose_pdbqt": docking.get("vina_pose_pdbqt", ""),
                    "pass_to_boltz": bool(boltz_selected_ids and mol_id in boltz_selected_ids),
                    "median_vina_score": docking_median if docking_median is not None else "",
                    "median_selection_score": docking_median if docking_median is not None else "",
                    "last_quartile_threshold": (
                        quartile_threshold if quartile_threshold is not None else ""
                    ),
                    "selection_quantile_threshold": (
                        quartile_threshold if quartile_threshold is not None else ""
                    ),
                    "boltz_vina_quantile": boltz_vina_quantile,
                    "boltz_selection_limit": boltz_max_molecules,
                }
            )

        with vina_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "molecule_id",
                    "drugbank_id",
                    "smiles",
                    "vina_score",
                    "svr_score",
                    "selection_score",
                    "selection_score_method",
                    "docking_status",
                    "vina_error",
                    "vina_ligand_pdbqt",
                    "vina_pose_pdbqt",
                    "pass_to_boltz",
                    "median_vina_score",
                    "median_selection_score",
                    "last_quartile_threshold",
                    "selection_quantile_threshold",
                    "boltz_vina_quantile",
                    "boltz_selection_limit",
                ],
            )
            writer.writeheader()
            writer.writerows(rows_for_csv)
        logger.info("Vina CSV written to %s", vina_csv_path)

    msa_checkpoint_tag = _msa_checkpoint_tag(
        boltz_msa_mode, boltz_msa_server_url, boltz_msa_path,
        boltz_template_path.read_text() if boltz_template_path else "",
    )
    boltz_checkpoint_name = f"boltz_{msa_checkpoint_tag}"
    boltz_checkpoint = load_checkpoint(run_paths.checkpoints, boltz_checkpoint_name)
    boltz_by_id = boltz_checkpoint.get("by_molecule", {}) if boltz_checkpoint else {}

    if run_boltz and boltz_selected_ids:
        pending_boltz = [
            (row["molecule_id"], row["smiles"])
            for row in prepared_rows
            if row["molecule_id"] in boltz_selected_ids
            and row.get("ligand_prep_status") == "completed"
            and not (
                row["molecule_id"] in boltz_by_id
                and boltz_by_id[row["molecule_id"]].get("boltz_status") == "completed"
            )
        ]
        if pending_boltz:
            parallel_results = run_boltz_parallel(
                repo_root=Path(__file__).resolve().parents[2],
                molecules=pending_boltz,
                logs_dir=run_paths.logs,
                boltz_results_dir=run_paths.boltz_results,
                template_path=boltz_template_path,
                gpu_ids=boltz_gpu_ids or [0],
                boltz_conda_env=boltz_conda_env,
                boltz_python_executable=boltz_python_executable,
                min_gpu_memory_mb=boltz_min_gpu_memory_mb,
                msa_mode=boltz_msa_mode,
                msa_cache_dir=boltz_msa_cache_dir or (runs_root / ".boltz_msa_cache"),
                msa_local_path=boltz_msa_path,
                msa_server_url=boltz_msa_server_url,
            )
            boltz_by_id.update(parallel_results)
            save_checkpoint(run_paths.checkpoints, boltz_checkpoint_name, {"by_molecule": boltz_by_id})

    for row in prepared_rows:
        molecule_id = row["molecule_id"]
        input_smiles = row["smiles"]
        canonical_smiles = row.get("canonical_smiles")
        base_result: dict[str, Any] = _merge_input_metadata({
            "molecule_id": molecule_id,
            "dataset": row.get("dataset") or row.get("datasets", ""),
            "smiles": input_smiles,
            "canonical_smiles": canonical_smiles,
            "ligand_prep_status": row.get("ligand_prep_status"),
            "ligand_prep_error": row.get("ligand_prep_error"),
            "docking_status": "skipped",
            "status": "completed",
            "error": "",
        }, row)

        if row.get("ligand_prep_status") != "completed":
            base_result["status"] = "failed"
            base_result["error"] = row.get("ligand_prep_error") or "Ligand prep failed"
            results.append(base_result)
            continue

        docking_result = vina_by_id.get(molecule_id)
        if docking_result is not None:
            base_result.update(docking_result)
        elif run_vina and receptor_path is not None and docking_setup is not None:
            base_result["docking_status"] = "failed"
            base_result["vina_error"] = "Docking result missing"
            base_result["vina_score"] = vina_fallback_score
        elif run_vina and receptor_path is None:
            base_result["docking_status"] = "skipped_no_receptor"
        elif run_vina and docking_setup is None:
            base_result["docking_status"] = "skipped_no_box"

        pass_to_boltz = True
        if boltz_selected_ids is not None:
            pass_to_boltz = molecule_id in boltz_selected_ids

        if molecule_id in missing_svr:
            boltz_result = {
                "boltz_status": "excluded_by_svr_failure",
                "error": "Excluded from Boltz-2 because SVR prediction is missing or invalid",
            }
        elif not pass_to_boltz:
            boltz_result = {
                "boltz_status": "filtered_out_by_vina",
                "error": f"Filtered out by {selection_method.upper()} quantile and top-score limit",
            }
        elif molecule_id in boltz_by_id and not (run_boltz and boltz_by_id[molecule_id].get("boltz_status") == "skipped"):
            boltz_result = boltz_by_id[molecule_id]
        elif run_boltz and boltz_gpu_ids:
            boltz_result = boltz_by_id.get(molecule_id, {
                "boltz_status": "failed",
                "error": "Parallel Boltz worker produced no result",
            })
        else:
            boltz_result = run_boltz_with_existing_wrapper(
                repo_root=Path(__file__).resolve().parents[2],
                molecule_id=molecule_id,
                smiles=input_smiles,
                run_boltz=run_boltz,
                logs_dir=run_paths.logs,
                boltz_results_dir=run_paths.boltz_results,
                template_path=boltz_template_path,
                boltz_conda_env=boltz_conda_env,
                boltz_python_executable=boltz_python_executable,
            )
            boltz_by_id[molecule_id] = boltz_result

        merged = {**base_result, **boltz_result}
        if merged.get("docking_status") == "failed":
            merged["status"] = "failed"
            merged["error"] = merged.get("vina_error", "Vina stage failed")
        if merged.get("boltz_status") == "filtered_out_by_vina":
            merged["status"] = "filtered"
            merged["error"] = (
                f"Did not pass {selection_method.upper()} quantile and top-score limit for Boltz"
            )
        if merged.get("boltz_status") == "excluded_by_svr_failure":
            merged["status"] = "filtered"
            merged["error"] = "Excluded from Boltz-2 because SVR prediction is missing or invalid"
        if merged.get("boltz_status") == "completed" and apply_ranking([merged])[0]["final_score"] is None:
            merged["status"] = "filtered"
            merged["error"] = "Boltz affinity or binder probability failed protocol threshold"
        if merged.get("boltz_status") == "failed":
            merged["status"] = "failed"
            merged["error"] = merged.get("error", "Boltz stage failed")
        results.append(merged)

    save_checkpoint(run_paths.checkpoints, boltz_checkpoint_name, {"by_molecule": boltz_by_id})

    ranked = apply_ranking(results)
    final_csv = write_final_results(ranked, run_paths.output / "final_results.csv")
    write_selected_candidates(ranked, run_paths.output / "selected_candidates.csv")

    logger.info("Run completed output_csv=%s receptor=%s", final_csv, receptor_path)
    return final_csv


def _run_multitarget(
    input_csv: Path, runs_root: Path, run_id: str, targets: list[dict[str, Any]],
    run_boltz: bool, boltz_max_molecules: int | None, boltz_vina_quantile: float,
    boltz_conda_env: str | None,
    boltz_python_executable: str | None, boltz_gpu_ids: list[int],
    boltz_requested_num_gpus: int | None,
    boltz_min_gpu_memory_mb: int, vina_options: dict[str, Any],
    boltz_msa_mode: str, boltz_msa_cache_dir: Path, boltz_msa_path: Path | None,
    boltz_msa_server_url: str,
) -> Path:
    """Dock every target, intersect favorable quartiles, then predict each pair."""
    if len(targets) != 2:
        raise ValueError("Multi-target mode requires exactly two targets")
    if boltz_max_molecules is not None and boltz_max_molecules <= 0:
        raise ValueError("boltz_max_molecules must be positive")
    if not 0.0 < boltz_vina_quantile <= 1.0:
        raise ValueError("boltz_vina_quantile must be greater than zero and at most one")
    names = [str(target["name"]) for target in targets]
    if len(set(names)) != 2 or any(not name.isidentifier() for name in names):
        raise ValueError("Target names must be distinct identifiers")
    paths = ensure_run_paths(runs_root, run_id)
    rows = read_input_csv(input_csv)
    target_identity = []
    for target in targets:
        target_copy = dict(target)
        for key in ("receptor_pdbqt", "receptor_pdb"):
            if target_copy.get(key):
                target_copy[f"{key}_sha256"] = content_sha256(Path(str(target_copy[key])))
        target_identity.append(target_copy)
    multi_config = {
        "mode": "multi_target",
        "targets": target_identity,
        "vina": vina_options,
        "boltz": {
            "enabled": run_boltz, "max_molecules": boltz_max_molecules,
            "selection_quantile": boltz_vina_quantile, "gpu_ids": boltz_gpu_ids,
            "requested_num_gpus": boltz_requested_num_gpus,
            "min_gpu_memory_mb": boltz_min_gpu_memory_mb,
            "conda_env": boltz_conda_env, "python_executable": boltz_python_executable,
        },
        "msa": {
            "mode": boltz_msa_mode, "path": str(boltz_msa_path) if boltz_msa_path else None,
            "path_sha256": content_sha256(boltz_msa_path), "server_url": boltz_msa_server_url,
        },
    }
    validate_run_compatibility(
        paths.checkpoints,
        _experiment_identity(input_csv, rows, None, {"targets": target_identity}, multi_config),
    )
    save_checkpoint(paths.output, "docking_setup", {"targets": targets})
    prep = load_checkpoint(paths.checkpoints, "ligand_prep")
    prepared = prep.get("rows") if prep else None
    if prepared is None:
        prepared = prepare_ligands(rows, paths.prepared)
        save_checkpoint(paths.checkpoints, "ligand_prep", {"rows": prepared})
    docked: dict[str, dict[str, Any]] = {}
    selected: list[set[str]] = []
    for target in targets:
        name = str(target["name"])
        receptor = Path(str(target["receptor_pdbqt"])).resolve()
        if not receptor.is_file():
            raise FileNotFoundError(receptor)
        checkpoint_name = f"vina_{name}"
        checkpoint = load_checkpoint(paths.checkpoints, checkpoint_name)
        by_id = checkpoint.get("by_molecule", {})
        pending = [row for row in prepared if row.get("ligand_prep_status") == "completed" and row["molecule_id"] not in by_id]
        if pending:
            by_id.update(run_vina_parallel(
                rows=pending, receptor_pdbqt=receptor,
                center=tuple(float(x) for x in target["box_center"]),
                box_size=tuple(float(x) for x in target["box_size"]),
                vina_results_dir=paths.vina_results / name,
                progress_csv_path=paths.output / f"vina_{name}_partial.csv",
                **vina_options,
            ))
            save_checkpoint(paths.checkpoints, checkpoint_name, {"by_molecule": by_id})
        docked[name] = by_id
        scores = [(mol_id, float(item["vina_score"])) for mol_id, item in by_id.items()
                  if item.get("docking_status") == "completed" and item.get("vina_score") is not None]
        chosen, threshold = _select_boltz_candidates(scores, None, boltz_vina_quantile)
        selected.append(chosen)
    intersection = set.intersection(*selected)
    # Apply the optional molecule limit only after both Vina selections intersect.
    # Mean rank treats both targets equally even if their energy scales differ.
    ranks: dict[str, dict[str, int]] = {}
    for name in names:
        ordered = sorted(
            ((mol_id, float(item["vina_score"])) for mol_id, item in docked[name].items()
             if item.get("docking_status") == "completed" and item.get("vina_score") is not None),
            key=lambda pair: (pair[1], pair[0]),
        )
        ranks[name] = {mol_id: position for position, (mol_id, _) in enumerate(ordered, 1)}
    ordered_intersection = sorted(
        intersection, key=lambda mol_id: (sum(ranks[name][mol_id] for name in names), mol_id)
    )
    eligible = set(ordered_intersection[:boltz_max_molecules]) if boltz_max_molecules is not None else intersection
    for name in names:
        scores = [float(item["vina_score"]) for item in docked[name].values()
                  if item.get("docking_status") == "completed" and item.get("vina_score") is not None]
        threshold = _percentile(sorted(scores), boltz_vina_quantile) if scores else None
        with (paths.output / f"vina_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["molecule_id", "vina_score", "docking_status", "quartile_threshold", "pass_quartile", "pass_to_boltz"])
            writer.writeheader()
            for row in prepared:
                mol_id = row["molecule_id"]
                item = docked[name].get(mol_id, {})
                writer.writerow({"molecule_id": mol_id, "vina_score": item.get("vina_score", ""),
                                 "docking_status": item.get("docking_status", "missing"),
                                 "quartile_threshold": threshold, "pass_quartile": mol_id in selected[names.index(name)],
                                 "pass_to_boltz": mol_id in eligible})
    templates: dict[str, Path] = {}
    if run_boltz and eligible:
        for target in targets:
            name = str(target["name"])
            source = Path(str(target.get("receptor_pdb") or target["receptor_pdbqt"])).resolve()
            template = paths.root / f"affinity_{name}.yaml"
            build_affinity_template_from_pdb(source, template, tuple(float(x) for x in target["box_center"]), radius=8.0, chain_id="A")
            templates[name] = template
    templates_signature = "|".join(templates[name].read_text() for name in names if name in templates)
    msa_checkpoint_tag = _msa_checkpoint_tag(
        boltz_msa_mode, boltz_msa_server_url, boltz_msa_path, templates_signature,
    )
    boltz_checkpoint_name = f"boltz_multi_{msa_checkpoint_tag}"
    boltz_checkpoint = load_checkpoint(paths.checkpoints, boltz_checkpoint_name)
    boltz_by_pair = boltz_checkpoint.get("by_pair", {}) if boltz_checkpoint else {}
    if run_boltz and eligible:
        # Resolve every target MSA serially before the first GPU worker starts.
        # Identical target sequences collapse to one content-addressed request.
        seen_sequences: set[str] = set()
        msa_fetcher = subprocess_msa_fetcher(
            Path(__file__).resolve().parents[2],
            boltz_conda_env,
            boltz_python_executable,
        ) if boltz_msa_mode == "auto" else None
        if boltz_msa_mode != "empty":
            for name in names:
                template_payload = yaml.safe_load(templates[name].read_text(encoding="utf-8"))
                for sequence in protein_sequences(template_payload):
                    if sequence in seen_sequences:
                        continue
                    seen_sequences.add(sequence)
                    prepared_msa = prepare_msa(
                        sequence, boltz_msa_cache_dir, boltz_msa_mode,
                        local_path=boltz_msa_path, server_url=boltz_msa_server_url,
                        fetcher=msa_fetcher,
                    )
                    assert prepared_msa is not None
                    print(
                        f"Boltz MSA {prepared_msa.source}: {prepared_msa.path} "
                        f"({prepared_msa.elapsed_seconds:.3f}s)"
                    )
        smiles_by_id = {row["molecule_id"]: row["smiles"] for row in prepared}
        for name in names:
            pending_pairs = [
                (mol_id, smiles_by_id[mol_id])
                for mol_id in ordered_intersection
                if mol_id in eligible
                and not (
                    f"{name}:{mol_id}" in boltz_by_pair
                    and boltz_by_pair[f"{name}:{mol_id}"].get("boltz_status") == "completed"
                )
            ]
            parallel = run_boltz_parallel(
                repo_root=Path(__file__).resolve().parents[2],
                molecules=pending_pairs,
                logs_dir=paths.logs / name,
                boltz_results_dir=paths.boltz_results / name,
                template_path=templates[name],
                gpu_ids=boltz_gpu_ids,
                boltz_conda_env=boltz_conda_env,
                boltz_python_executable=boltz_python_executable,
                min_gpu_memory_mb=boltz_min_gpu_memory_mb,
                msa_mode=boltz_msa_mode,
                msa_cache_dir=boltz_msa_cache_dir,
                msa_local_path=boltz_msa_path,
                msa_server_url=boltz_msa_server_url,
            )
            boltz_by_pair.update({f"{name}:{mol_id}": value for mol_id, value in parallel.items()})
            save_checkpoint(paths.checkpoints, boltz_checkpoint_name, {"by_pair": boltz_by_pair})
    results = []
    for row in prepared:
        mol_id = row["molecule_id"]
        result: dict[str, Any] = _merge_input_metadata(
            {"molecule_id": mol_id, "smiles": row["smiles"], "ligand_prep_status": row.get("ligand_prep_status"), "status": "completed", "error": "", "pass_to_boltz": mol_id in eligible},
            row,
        )
        for name in names:
            item = docked[name].get(mol_id, {})
            result[f"{name}_docking_status"] = item.get("docking_status", "missing")
            result[f"{name}_vina_score"] = item.get("vina_score")
        if row.get("ligand_prep_status") != "completed":
            result.update(status="failed", error=row.get("ligand_prep_error", "Ligand preparation failed"))
        elif mol_id not in eligible:
            reason = ("Docking score outside configured Vina quantile for at least one target"
                      if mol_id not in intersection else "Outside configured Boltz molecule limit")
            result.update(status="filtered", error=reason)
        else:
            for name in names:
                pair_key = f"{name}:{mol_id}"
                if pair_key not in boltz_by_pair or (run_boltz and boltz_by_pair[pair_key].get("boltz_status") == "skipped"):
                    if run_boltz:
                        boltz_by_pair[pair_key] = {
                            "boltz_status": "failed",
                            "error": "Parallel Boltz worker produced no result",
                        }
                    else:
                        boltz_by_pair[pair_key] = run_boltz_with_existing_wrapper(
                            repo_root=Path(__file__).resolve().parents[2], molecule_id=mol_id,
                            smiles=row["smiles"], run_boltz=run_boltz,
                            logs_dir=paths.logs / name, boltz_results_dir=paths.boltz_results / name,
                            template_path=templates.get(name), boltz_conda_env=boltz_conda_env,
                            boltz_python_executable=boltz_python_executable,
                        )
                    save_checkpoint(paths.checkpoints, boltz_checkpoint_name, {"by_pair": boltz_by_pair})
                result.update({f"{name}_{key}": value for key, value in boltz_by_pair[pair_key].items()})
            if run_boltz and any(result.get(f"{name}_boltz_status") == "failed" for name in names):
                result.update(status="failed", error="Boltz failed for at least one target")
        results.append(result)
    ranked = apply_ranking(results, names)
    for result in ranked:
        if run_boltz and result["pass_to_boltz"] and result["status"] == "completed" and result["final_score"] is None:
            result.update(status="filtered", error="Boltz affinity or binder probability failed for at least one target")
    final_csv = write_final_results(ranked, paths.output / "final_results.csv")
    write_selected_candidates(ranked, paths.output / "selected_candidates.csv")
    return final_csv
