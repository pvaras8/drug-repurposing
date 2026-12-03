"""I/O helpers for the repurposing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
from typing import Any


REQUIRED_COLUMNS = {"smiles"}
EXCLUDED_OUTPUT_COLUMNS = {
    "log",
    "boltz_log",
    "boltz_note",
    "boltz_output_dir",
    "ligand_prep_error",
}


@dataclass(frozen=True)
class RunPaths:
    """Filesystem layout for one pipeline run."""

    root: Path
    prepared: Path
    vina_results: Path
    boltz_results: Path
    output: Path
    logs: Path
    checkpoints: Path


def read_input_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read and validate molecule rows from the input CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Input CSV has no header")

        headers = set(reader.fieldnames)
        smiles_candidates = ["smiles", "SMILES"]
        smiles_key = next((key for key in smiles_candidates if key in headers), None)
        missing = set()
        if smiles_key is None:
            missing = REQUIRED_COLUMNS
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"Input CSV missing required columns: {missing_text}")

        rows: list[dict[str, str]] = []
        used_ids: set[str] = set()
        for idx, row in enumerate(reader, start=1):
            smiles = (row.get(smiles_key) or "").strip()
            if not smiles:
                continue

            base_id = (
                (row.get("molecule_id") or "").strip()
                or (row.get("drugbank_id") or "").strip()
                or (row.get("external_id") or "").strip()
            )
            molecule_id = base_id or f"row_{idx:05d}"
            if molecule_id in used_ids:
                molecule_id = f"{molecule_id}_{idx:05d}"
            used_ids.add(molecule_id)

            clean_row = {key: (value or "").strip() for key, value in row.items()}
            clean_row["molecule_id"] = molecule_id
            clean_row["smiles"] = smiles
            rows.append(clean_row)

    if not rows:
        raise ValueError("Input CSV has no valid rows with smiles")
    return rows


def ensure_run_paths(runs_root: Path, run_id: str) -> RunPaths:
    """Create the run directory structure under runs/run_XXX."""
    root = runs_root / run_id
    prepared = root / "prepared"
    vina_results = root / "vina_results"
    boltz_results = root / "boltz_results"
    output = root / "output"
    logs = root / "logs"
    checkpoints = root / ".checkpoints"

    for path in (root, prepared, vina_results, boltz_results, output, logs, checkpoints):
        path.mkdir(parents=True, exist_ok=True)

    return RunPaths(
        root=root,
        prepared=prepared,
        vina_results=vina_results,
        boltz_results=boltz_results,
        output=output,
        logs=logs,
        checkpoints=checkpoints,
    )


def write_final_results(results: list[dict[str, Any]], output_path: Path) -> Path:
    """Write a normalized final results CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        headers = ["molecule_id", "smiles", "status", "error"]
    else:
        header_set: set[str] = set()
        for result in results:
            header_set.update(result.keys())
        header_set -= EXCLUDED_OUTPUT_COLUMNS
        preferred = [
            "molecule_id",
            "smiles",
            "ligand_prep_status",
            "docking_status",
            "boltz_status",
            "status",
            "error",
            "boltz_affinity_pred_value",
            "boltz_affinity_probability_binary",
            "pIC50",
            "boltz_score",
            "final_score",
            "boltz_rank",
            "final_rank",
        ]
        rest = sorted(key for key in header_set if key not in preferred)
        headers = [key for key in preferred if key in header_set] + rest

    _atomic_write_csv(output_path, headers, results)
    return output_path


def write_selected_candidates(results: list[dict[str, Any]], output_path: Path) -> Path:
    """Write candidates selected by the existing final ranking protocol."""
    selected = [
        row for row in results
        if row.get("status") == "completed"
        and row.get("final_rank") is not None
        and row.get("final_score") is not None
    ]
    selected.sort(key=lambda row: (int(row["final_rank"]), str(row.get("molecule_id", ""))))
    # Use the complete result schema even for an empty selection so consumers
    # receive a useful, valid header-only file.
    schema_rows = selected or results
    if schema_rows:
        header_set = set().union(*(row.keys() for row in schema_rows)) - EXCLUDED_OUTPUT_COLUMNS
        preferred = ["molecule_id", "smiles", "status", "final_score", "final_rank"]
        headers = [key for key in preferred if key in header_set]
        headers += sorted(key for key in header_set if key not in preferred)
    else:
        headers = ["molecule_id", "smiles", "status", "final_score", "final_rank"]
    _atomic_write_csv(output_path, headers, selected)
    return output_path


def _atomic_write_csv(
    output_path: Path, headers: list[str], rows: list[dict[str, Any]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in headers})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def checkpoint_path(checkpoints_dir: Path, stage: str) -> Path:
    """Return checkpoint file path for a stage."""
    return checkpoints_dir / f"{stage}.json"


def load_checkpoint(checkpoints_dir: Path, stage: str) -> dict[str, Any]:
    """Load stage checkpoint state if it exists."""
    path = checkpoint_path(checkpoints_dir, stage)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_checkpoint(checkpoints_dir: Path, stage: str, data: dict[str, Any]) -> Path:
    """Persist stage checkpoint state atomically."""
    path = checkpoint_path(checkpoints_dir, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return path


def content_sha256(path: Path | None) -> str | None:
    """Return a content digest without relying on path or modification time."""
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run_compatibility(checkpoints_dir: Path, experiment: dict[str, Any]) -> Path:
    """Create or validate the immutable scientific identity of a run.

    Existing checkpoints without a manifest are deliberately not guessed to be
    compatible. They remain untouched and require a new run ID.
    """
    manifest_path = checkpoints_dir / "experiment_manifest.json"
    canonical = json.loads(json.dumps(experiment, sort_keys=True, default=str))
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != canonical:
            raise RuntimeError(
                "Run checkpoint compatibility mismatch. Existing results were not reused or "
                "overwritten; choose a new --run-id."
            )
        return manifest_path
    historical = sorted(
        path.name for path in checkpoints_dir.glob("*.json")
        if path.name != manifest_path.name
    )
    if historical:
        raise RuntimeError(
            "Historical checkpoints have no experiment compatibility manifest "
            f"({', '.join(historical)}). They were not reused; choose a new --run-id."
        )
    save_checkpoint(checkpoints_dir, "experiment_manifest", canonical)
    return manifest_path
