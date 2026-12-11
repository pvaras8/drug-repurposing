#!/usr/bin/env python
"""Evaluate every molecule in a CSV directly with Boltz-2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # Keep the package tree ahead of the repository-level boltz.py compatibility
    # script, which otherwise shadows src/boltz when launched from the repo root.
    sys.path.insert(0, str(SRC_DIR))

import yaml

from repurposing_pipeline.io import (
    content_sha256,
    load_checkpoint,
    read_input_csv,
    save_checkpoint,
    validate_run_compatibility,
)
from repurposing_pipeline.ranking import score_boltz
from repurposing_pipeline.wrappers.affinity_template_wrapper import (
    _extract_sequence_mapping,
    _parse_atoms,
    _residues_within_radius,
)
from repurposing_pipeline.wrappers.boltz_wrapper import run_boltz_parallel


OUTPUT_FIELDS = [
    "molecule_id",
    "smiles",
    "boltz_affinity_pred_value",
    "boltz_affinity_probability_binary",
    "boltz_status",
    "boltz_error",
    "passes_usual_protocol",
    "final_score",
    "final_rank",
]


def _parse_triplet(value: str) -> tuple[float, float, float]:
    values = tuple(float(part.strip()) for part in value.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers")
    return values


def _template_ligand(template: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    ligands = []
    for item in template.get("sequences", []):
        if isinstance(item, dict) and isinstance(item.get("ligand"), dict):
            ligands.append(item["ligand"])
    if len(ligands) != 1:
        raise ValueError("Boltz-only template must contain exactly one ligand entity")
    ligand_id = str(ligands[0].get("id", ""))
    if not ligand_id:
        raise ValueError("Boltz ligand entity has no id")
    # run_boltz_parallel currently replaces sequences[1].ligand.smiles.
    sequences = template.get("sequences", [])
    if (
        len(sequences) < 2
        or not isinstance(sequences[1], dict)
        or sequences[1].get("ligand") is not ligands[0]
    ):
        raise ValueError("Template ligand must be sequences[1] for the existing Boltz wrapper")
    return ligand_id, ligands[0]


def validate_template(
    template_path: Path,
    receptor_pdbqt: Path | None,
    pocket_center: tuple[float, float, float] | None,
    pocket_radius: float,
) -> dict[str, Any]:
    """Validate affinity entities and, when supplied, receptor/pocket identity."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Boltz template not found: {template_path}")
    template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    if not isinstance(template, dict):
        raise ValueError("Boltz template root must be a mapping")
    ligand_id, _ = _template_ligand(template)
    proteins = [
        item["protein"] for item in template.get("sequences", [])
        if isinstance(item, dict) and isinstance(item.get("protein"), dict)
    ]
    if len(proteins) != 1:
        raise ValueError("Boltz-only template must contain exactly one protein entity")
    protein_id = str(proteins[0].get("id", ""))
    template_sequence = "".join(str(proteins[0].get("sequence", "")).split()).upper()
    if not protein_id or not template_sequence:
        raise ValueError("Template protein must have an id and sequence")

    pockets = [
        item["pocket"] for item in template.get("constraints", [])
        if isinstance(item, dict) and isinstance(item.get("pocket"), dict)
    ]
    affinities = [
        item["affinity"] for item in template.get("properties", [])
        if isinstance(item, dict) and isinstance(item.get("affinity"), dict)
    ]
    if len(pockets) != 1 or str(pockets[0].get("binder", "")) != ligand_id:
        raise ValueError("Template must contain one pocket constraint for its ligand")
    if len(affinities) != 1 or str(affinities[0].get("binder", "")) != ligand_id:
        raise ValueError("Template must contain one affinity property for its ligand")

    contacts = [[str(value[0]), int(value[1])] for value in pockets[0].get("contacts", [])]
    if not contacts:
        raise ValueError("Template pocket constraint contains no contacts")
    summary: dict[str, Any] = {
        "template_sha256": content_sha256(template_path),
        "protein_id": protein_id,
        "protein_sequence_sha256": hashlib.sha256(template_sequence.encode()).hexdigest(),
        "protein_sequence_length": len(template_sequence),
        "ligand_id": ligand_id,
        "contacts": contacts,
        "contacts_count": len(contacts),
    }

    if receptor_pdbqt is not None:
        if not receptor_pdbqt.is_file():
            raise FileNotFoundError(f"Receptor PDBQT not found: {receptor_pdbqt}")
        atoms = _parse_atoms(receptor_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines())
        if not atoms:
            raise ValueError(f"No receptor atoms parsed from {receptor_pdbqt}")
        receptor_sequence, unknown, residue_to_position, ordered_residues = (
            _extract_sequence_mapping(atoms, chain_id=protein_id)
        )
        if receptor_sequence != template_sequence:
            raise ValueError(
                "Template protein sequence does not match the expected receptor "
                f"chain {protein_id}"
            )
        summary.update({
            "receptor_sha256": content_sha256(receptor_pdbqt),
            "receptor_unknown_residues": unknown,
        })
        if pocket_center is not None:
            selected_residues = [
                residue for residue in _residues_within_radius(
                    atoms=atoms, center=pocket_center, radius=pocket_radius,
                )
                if residue[0] == protein_id
            ]
            expected_contacts = []
            validated_contacts = []
            for chain, resseq, icode, resname, distance in selected_residues:
                identity = (chain, resseq, icode)
                if identity not in residue_to_position:
                    raise ValueError(f"Pocket residue is absent from template sequence: {identity}")
                yaml_position = residue_to_position[identity]
                mapped = ordered_residues[yaml_position - 1]
                if mapped != (chain, resseq, icode, resname):
                    raise ValueError(
                        f"Pocket mapping mismatch: selected={(chain, resseq, icode, resname)} "
                        f"mapped={mapped}"
                    )
                expected_contacts.append([chain, yaml_position])
                validated_contacts.append({
                    "chain": chain,
                    "resseq": resseq,
                    "insertion_code": icode,
                    "resname": resname,
                    "minimum_distance_angstrom": distance,
                    "yaml_position": yaml_position,
                })
            if contacts != expected_contacts:
                raise ValueError(
                    "Template pocket contacts do not match the expected receptor, center, "
                    f"and radius {pocket_radius:g}"
                )
            summary["pocket_center"] = list(pocket_center)
            summary["pocket_radius"] = pocket_radius
            summary["validated_contact_mapping"] = validated_contacts
    elif pocket_center is not None:
        raise ValueError("--pocket-center requires --receptor-pdbqt for validation")
    return summary


def resolve_gpu_ids(num_gpus: int, gpu_ids: list[int] | None = None) -> list[int]:
    """Use scheduler-visible numeric GPUs, or discover host GPUs with nvidia-smi."""
    if num_gpus <= 0:
        raise ValueError("--num-gpus must be positive")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        if not tokens:
            raise RuntimeError("CUDA_VISIBLE_DEVICES exposes no GPUs")
        try:
            available = [int(token) for token in tokens]
        except ValueError as exc:
            raise ValueError("CUDA_VISIBLE_DEVICES must contain numeric GPU identifiers") from exc
    else:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode != 0:
            raise RuntimeError(f"Could not discover GPUs with nvidia-smi: {probe.stderr.strip()}")
        available = [int(line.strip()) for line in probe.stdout.splitlines() if line.strip()]
    requested = gpu_ids if gpu_ids is not None else available
    selected = [gpu_id for gpu_id in requested if gpu_id in available][:num_gpus]
    if not selected:
        raise RuntimeError(f"None of the requested GPUs are available: available={available}")
    if len(selected) != len(set(selected)):
        raise ValueError("GPU identifiers must not contain duplicates")
    return selected


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in OUTPUT_FIELDS} for row in rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _output_rows(
    molecules: list[dict[str, str]], results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for molecule in molecules:
        molecule_id = molecule["molecule_id"]
        result = results.get(molecule_id, {
            "boltz_status": "failed", "error": "Boltz produced no result",
        })
        protocol_score = score_boltz(result)
        rows.append({
            "molecule_id": molecule_id,
            "smiles": molecule["smiles"],
            "boltz_affinity_pred_value": result.get("boltz_affinity_pred_value", ""),
            "boltz_affinity_probability_binary": result.get(
                "boltz_affinity_probability_binary", "",
            ),
            "boltz_status": result.get("boltz_status", "failed"),
            "boltz_error": result.get("error", ""),
            "passes_usual_protocol": protocol_score is not None,
            "final_score": protocol_score if protocol_score is not None else "",
            "final_rank": "",
        })
    passing = sorted(
        (row for row in rows if row["passes_usual_protocol"]),
        key=lambda row: (-float(row["final_score"]), row["molecule_id"]),
    )
    for rank, row in enumerate(passing, 1):
        row["final_rank"] = rank
    return sorted(
        rows,
        key=lambda row: (
            not row["passes_usual_protocol"],
            int(row["final_rank"]) if row["final_rank"] != "" else math.inf,
            row["molecule_id"],
        ),
    )


def run(args: argparse.Namespace) -> Path:
    input_csv = args.input_csv.resolve()
    template_path = args.template.resolve()
    runs_root = args.runs_root.resolve()
    run_root = runs_root / args.run_id
    output_dir = run_root / "output"
    checkpoints_dir = run_root / ".checkpoints"
    logs_dir = run_root / "logs"
    results_dir = run_root / "boltz_results"
    molecules = read_input_csv(input_csv)
    template_summary = validate_template(
        template_path,
        args.receptor_pdbqt.resolve() if args.receptor_pdbqt else None,
        args.pocket_center,
        args.pocket_radius,
    )
    if args.validate_only:
        print(json.dumps(template_summary, indent=2, sort_keys=True))
        print("Validation completed; no Boltz predictions were launched.")
        return template_path
    manifest_path = checkpoints_dir / "experiment_manifest.json"
    if run_root.exists() and any(run_root.iterdir()) and not manifest_path.is_file():
        raise RuntimeError(
            f"Run directory already exists without a compatible manifest: {run_root}. "
            "Nothing was overwritten; choose a new --run-id."
        )
    gpu_ids = resolve_gpu_ids(args.num_gpus, args.gpu_ids)
    identity = {
        "mode": "boltz_only_v1",
        "input_csv": str(input_csv),
        "input_sha256": content_sha256(input_csv),
        "molecules": [[row["molecule_id"], row["smiles"]] for row in molecules],
        "template": str(template_path),
        "template_validation": template_summary,
        "boltz_conda_env": args.boltz_conda_env,
        "msa_mode": args.msa_mode,
        "msa_cache_dir": str(args.msa_cache_dir.resolve()),
        "msa_path": str(args.msa_path.resolve()) if args.msa_path else None,
        "msa_server_url": args.msa_server_url.rstrip("/"),
    }
    validate_run_compatibility(checkpoints_dir, identity)
    checkpoint = load_checkpoint(checkpoints_dir, "boltz_results")
    by_molecule: dict[str, dict[str, Any]] = checkpoint.get("by_molecule", {})
    pending = [
        (row["molecule_id"], row["smiles"]) for row in molecules
        if by_molecule.get(row["molecule_id"], {}).get("boltz_status") != "completed"
    ]
    if pending:
        fresh = run_boltz_parallel(
            repo_root=REPO_ROOT,
            molecules=pending,
            logs_dir=logs_dir,
            boltz_results_dir=results_dir,
            template_path=template_path,
            gpu_ids=gpu_ids,
            boltz_conda_env=args.boltz_conda_env,
            min_gpu_memory_mb=args.min_gpu_memory_mb,
            msa_mode=args.msa_mode,
            msa_cache_dir=args.msa_cache_dir.resolve(),
            msa_local_path=args.msa_path.resolve() if args.msa_path else None,
            msa_server_url=args.msa_server_url,
        )
        by_molecule.update(fresh)
        save_checkpoint(checkpoints_dir, "boltz_results", {"by_molecule": by_molecule})
    output_path = output_dir / "boltz_only_results.csv"
    _atomic_csv(output_path, _output_rows(molecules, by_molecule))
    (output_dir / "template_validation.json").write_text(
        json.dumps(template_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(f"Template validated: protein={template_summary['protein_id']} "
          f"sequence_length={template_summary['protein_sequence_length']} "
          f"contacts={template_summary['contacts_count']}")
    print(f"GPUs: {gpu_ids}; molecules={len(molecules)}; pending={len(pending)}")
    print(f"Results: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a CSV directly with Boltz-2; no Vina, SVR, or quantile filters",
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--boltz-conda-env", default="boltz2")
    parser.add_argument("--msa-mode", choices=("empty", "auto", "local"), default="auto")
    parser.add_argument("--msa-cache-dir", type=Path, required=True)
    parser.add_argument("--msa-path", type=Path)
    parser.add_argument("--msa-server-url", default="https://api.colabfold.com")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--gpu-ids", type=lambda text: [int(x) for x in text.split(",")], default=None)
    parser.add_argument("--min-gpu-memory-mb", type=int, default=0)
    parser.add_argument("--receptor-pdbqt", type=Path)
    parser.add_argument("--pocket-center", type=_parse_triplet)
    parser.add_argument("--pocket-radius", type=float, default=8.0)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
