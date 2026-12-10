#!/usr/bin/env python3
"""Run docking + downstream pipeline without the Click CLI entrypoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from repurposing_pipeline.io import ensure_run_paths
from repurposing_pipeline.pipeline import run_pipeline
from repurposing_pipeline.wrappers.meeko_wrapper import (
    parse_triplet,
    receptor_seems_protonated,
    validate_box,
)
from repurposing_pipeline.wrappers.svr_affinity_wrapper import validate_affinity_cfg


def _load_vina_config(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid config format in {path}: expected JSON object")
    return loaded


def _resolve_gpu_ids(configured_ids: list[int], enabled: bool) -> list[int]:
    """Map requested logical IDs to the scheduler-authorized numeric devices.

    Requests beyond the visible allocation are clipped, allowing a four-GPU
    default to run safely on jobs allocated one, two, or three GPUs.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return configured_ids
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if not tokens:
        if enabled:
            raise RuntimeError("Boltz requested but CUDA_VISIBLE_DEVICES exposes no GPUs")
        return []
    resolved: list[int] = []
    for logical_id in configured_ids:
        if logical_id < 0 or logical_id >= len(tokens):
            continue
        try:
            resolved.append(int(tokens[logical_id]))
        except ValueError as exc:
            raise ValueError(
                "CUDA_VISIBLE_DEVICES uses non-numeric device identifiers; this Boltz "
                "launcher currently requires numeric scheduler-visible GPU IDs"
            ) from exc
    if enabled and not resolved:
        raise RuntimeError(
            "Boltz requested but none of the configured logical GPU IDs are present "
            "in CUDA_VISIBLE_DEVICES"
        )
    return resolved


def _resolve_boltz_max_molecules(
    vina_cfg: dict[str, object], cli_limit: int | None,
) -> int | None:
    """Resolve an optional explicit Boltz cap; omitted and null are unlimited."""
    value = cli_limit if cli_limit is not None else vina_cfg.get("boltz_max_molecules", None)
    if value is None:
        return None
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError("--boltz-max-molecules must be a positive integer")
    try:
        limit = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("--boltz-max-molecules must be a positive integer") from exc
    if limit <= 0:
        raise ValueError("--boltz-max-molecules must be a positive integer")
    return limit


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Vina docking pipeline")
    parser.add_argument(
        "--input-csv",
        default=str(REPO_ROOT / "input_csvs/drugbank_smiles_con_id.csv"),
        help="Input CSV with at least molecule_id, smiles columns",
    )
    parser.add_argument(
        "--receptor-ready-pdbqt",
        default="",
        help="Prepared receptor PDBQT path (required for one target)",
    )
    parser.add_argument(
        "--receptor-pdb",
        default="",
        help="Optional original receptor PDB path (if omitted, PDBQT is used to rebuild Boltz template)",
    )
    parser.add_argument(
        "--pocket-center",
        default="-27.66,51.89,20.25",
        help="Pocket center x,y,z",
    )
    parser.add_argument(
        "--pocket-size",
        default="20,20,20",
        help="Pocket size x,y,z",
    )
    parser.add_argument("--runs-root", default=str(REPO_ROOT / "runs"), help="Runs root")
    parser.add_argument("--run-id", default="run_001", help="Run id")
    parser.add_argument(
        "--vina-config",
        default=str(REPO_ROOT / "config/vina.json"),
        help="Vina JSON config path",
    )
    parser.add_argument("--run-boltz", action="store_true", help="Run boltz stage")
    parser.add_argument("--targets-json", default="", help="JSON file containing exactly two targets (name, receptor_pdbqt, optional receptor_pdb, box_center, box_size)")
    parser.add_argument(
        "--boltz-max-molecules",
        type=int,
        default=None,
        help="Maximum molecules sent to Boltz after Vina selection (configurable; null means no limit)",
    )
    parser.add_argument(
        "--boltz-vina-quantile",
        type=float,
        default=None,
        help="Fraction of best Vina results sent to Boltz (0 < q <= 1; 1 sends all)",
    )
    parser.add_argument(
        "--boltz-conda-env",
        default="",
        help="Conda env name where Boltz should run (e.g., boltz2)",
    )
    parser.add_argument(
        "--boltz-python-executable",
        default="",
        help="Absolute Python path for Boltz env (overrides --boltz-conda-env)",
    )
    parser.add_argument(
        "--boltz-msa-mode", choices=("empty", "auto", "local"), default=None,
        help="Boltz MSA policy (default: empty; auto caches ColabFold; local uses --boltz-msa-path)",
    )
    parser.add_argument(
        "--boltz-msa-path", default="",
        help="Existing .a3m file, or hash-addressed A3M directory, for local MSA mode",
    )
    parser.add_argument(
        "--boltz-msa-cache-dir", default="",
        help="Persistent shared MSA cache (default: <runs-root>/.boltz_msa_cache)",
    )
    parser.add_argument(
        "--allow-non-protonated-receptor",
        action="store_true",
        help="Continue even if receptor appears weakly protonated",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Disable interactive confirmation prompts",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit to first N valid input rows (0 means all)",
    )
    return parser.parse_args()


def _build_limited_csv(input_csv: Path, output_csv: Path, limit: int) -> Path:
    """Write a subset CSV containing the first N valid rows by SMILES presence."""
    if limit <= 0:
        return input_csv
    if output_csv.exists():
        return output_csv

    with input_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {input_csv}")

        fieldnames = list(reader.fieldnames)
        smiles_key = "smiles" if "smiles" in fieldnames else "SMILES" if "SMILES" in fieldnames else None
        if smiles_key is None:
            raise ValueError("Input CSV missing SMILES/smiles column")

        rows: list[dict[str, str]] = []
        for row in reader:
            smiles = (row.get(smiles_key) or "").strip()
            if not smiles:
                continue
            rows.append(row)
            if len(rows) >= limit:
                break

    if not rows:
        raise ValueError("No valid rows found while building limited input CSV")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def main() -> None:
    args = _parse_args()

    input_csv = Path(args.input_csv).resolve()
    receptor_path = Path(args.receptor_ready_pdbqt).resolve() if args.receptor_ready_pdbqt else None
    receptor_pdb_path = Path(args.receptor_pdb).resolve() if args.receptor_pdb else None
    runs_root = Path(args.runs_root).resolve()
    vina_config_path = Path(args.vina_config).resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    targets = None
    if args.targets_json:
        targets = json.loads(Path(args.targets_json).read_text(encoding="utf-8"))
        if not isinstance(targets, list) or len(targets) != 2:
            raise ValueError("--targets-json must contain exactly two target objects")
    if targets:
        for target in targets:
            for key in ("name", "receptor_pdbqt", "box_center", "box_size"):
                if key not in target:
                    raise ValueError(f"Target missing {key}")
            if not Path(target["receptor_pdbqt"]).is_file():
                raise FileNotFoundError(target["receptor_pdbqt"])
            if target.get("receptor_pdb") and not Path(target["receptor_pdb"]).is_file():
                raise FileNotFoundError(target["receptor_pdb"])
            validate_box(tuple(target["box_center"]), tuple(target["box_size"]))
    if not targets and (receptor_path is None or not receptor_path.exists()):
        raise FileNotFoundError(f"Receptor PDBQT not found: {receptor_path}")
    if receptor_pdb_path is not None and not receptor_pdb_path.exists():
        raise FileNotFoundError(f"Receptor PDB not found: {receptor_pdb_path}")

    center = parse_triplet(args.pocket_center)
    box_size = parse_triplet(args.pocket_size)
    validate_box(center, box_size)

    protonated, atom_count, hydrogen_count, hydrogen_ratio = receptor_seems_protonated(receptor_path) if not targets else (True, 0, 0, 0.0)
    if not protonated:
        print(
            "WARNING: receptor seems weakly protonated "
            f"(atoms={atom_count}, H={hydrogen_count}, ratio={hydrogen_ratio:.3f})."
        )
        print("Se recomienda protonar antes de docking.")
        if not args.allow_non_protonated_receptor:
            if args.no_prompt:
                raise RuntimeError(
                    "Receptor may be non-protonated. Use --allow-non-protonated-receptor to continue"
                )
            reply = input("Quieres continuar de todas formas? [y/N]: ").strip().lower()
            if reply not in {"y", "yes", "s", "si"}:
                raise RuntimeError("Docking cancelled by user")

    vina_cfg = _load_vina_config(vina_config_path)

    run_vina = bool(vina_cfg.get("run_vina", True))
    vina_num_processors = int(vina_cfg.get("num_processors", -1))
    vina_cpu_per_job = int(vina_cfg.get("vina_cpu_per_job", 1))
    vina_exhaustiveness = int(vina_cfg.get("exhaustiveness", 16))
    vina_n_poses = int(vina_cfg.get("n_poses", 10))
    vina_write_n_poses = int(vina_cfg.get("write_n_poses", 10))
    vina_energy_range = float(vina_cfg.get("energy_range", 3.0))
    vina_fallback_score = float(vina_cfg.get("fallback_score", -1.0))
    vina_timeout_seconds = int(vina_cfg.get("timeout_seconds", 300))
    vina_max_mw = float(vina_cfg.get("max_mw", 600.0))
    vina_sf_name = str(vina_cfg.get("sf_name", "vina"))
    vina_embed_seed = int(vina_cfg.get("embed_seed", 42))
    vina_seed = int(vina_cfg.get("vina_seed", 12345))
    vina_save_every = int(vina_cfg.get("save_every", 25))
    boltz_conda_env = str(vina_cfg.get("boltz_conda_env", "")).strip()
    boltz_python_executable = str(vina_cfg.get("boltz_python_executable", "")).strip()
    boltz_max_molecules = _resolve_boltz_max_molecules(
        vina_cfg, args.boltz_max_molecules,
    )
    boltz_vina_quantile = float(vina_cfg.get("boltz_vina_quantile", 0.25))
    boltz_num_gpus = int(vina_cfg.get("boltz_num_gpus", 4))
    if not 1 <= boltz_num_gpus <= 4:
        raise ValueError("boltz_num_gpus must be between 1 and 4")
    configured_gpu_ids = vina_cfg.get("boltz_gpu_ids", list(range(boltz_num_gpus)))
    if not isinstance(configured_gpu_ids, list) or not configured_gpu_ids:
        raise ValueError("boltz_gpu_ids must be a non-empty JSON list")
    if len(configured_gpu_ids) < boltz_num_gpus:
        raise ValueError("boltz_gpu_ids contains fewer devices than boltz_num_gpus")
    logical_gpu_ids = [int(gpu_id) for gpu_id in configured_gpu_ids[:boltz_num_gpus]]
    boltz_gpu_ids = _resolve_gpu_ids(logical_gpu_ids, enabled=args.run_boltz)
    if len(set(boltz_gpu_ids)) != len(boltz_gpu_ids):
        raise ValueError("boltz_gpu_ids must not contain duplicates")
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
    print(
        "Boltz GPU configuration: "
        f"requested={boltz_num_gpus} logical_ids={logical_gpu_ids} "
        f"CUDA_VISIBLE_DEVICES={visible_devices!r} effective_devices={boltz_gpu_ids}"
    )
    boltz_min_gpu_memory_mb = max(0, int(vina_cfg.get("boltz_min_gpu_memory_mb", 0)))
    boltz_msa_mode = str(vina_cfg.get("boltz_msa_mode", "empty"))
    if args.boltz_msa_mode is not None:
        boltz_msa_mode = args.boltz_msa_mode
    if boltz_msa_mode not in {"empty", "auto", "local"}:
        raise ValueError("boltz_msa_mode must be empty, auto, or local")
    boltz_msa_path_raw = args.boltz_msa_path or str(vina_cfg.get("boltz_msa_path", ""))
    boltz_msa_path = Path(boltz_msa_path_raw).resolve() if boltz_msa_path_raw else None
    if boltz_msa_mode == "local" and boltz_msa_path is None:
        raise ValueError("--boltz-msa-path is required with --boltz-msa-mode local")
    boltz_msa_cache_raw = args.boltz_msa_cache_dir or str(vina_cfg.get("boltz_msa_cache_dir", ""))
    boltz_msa_cache_dir = (
        Path(boltz_msa_cache_raw).resolve() if boltz_msa_cache_raw
        else (runs_root / ".boltz_msa_cache")
    )
    boltz_msa_server_url = str(
        vina_cfg.get("boltz_msa_server_url", "https://api.colabfold.com")
    ).rstrip("/")
    affinity_cfg: dict = dict(vina_cfg.get("affinity", {"enabled": False}))
    affinity_cfg.setdefault("enabled", False)
    validate_affinity_cfg(affinity_cfg)

    # CLI arguments override config when provided.
    if args.boltz_vina_quantile is not None:
        boltz_vina_quantile = args.boltz_vina_quantile
    if not 0.0 < boltz_vina_quantile <= 1.0:
        raise ValueError("--boltz-vina-quantile must be greater than zero and at most one")
    if args.boltz_conda_env.strip():
        boltz_conda_env = args.boltz_conda_env.strip()
    if args.boltz_python_executable.strip():
        boltz_python_executable = args.boltz_python_executable.strip()

    run_paths = ensure_run_paths(runs_root, args.run_id)

    input_for_run = input_csv
    if args.limit > 0:
        input_digest = hashlib.sha256(input_csv.read_bytes()).hexdigest()[:12]
        subset_csv = (
            runs_root / ".limited_inputs" / f"input_first_{args.limit}_{input_digest}.csv"
        )
        input_for_run = _build_limited_csv(input_csv=input_csv, output_csv=subset_csv, limit=args.limit)
        print(f"Using limited input CSV: {input_for_run}")

    docking_setup = {
        "receptor_mode": "ready",
        "receptor_pdbqt": str(receptor_path),
        "receptor_pdb": str(receptor_pdb_path) if receptor_pdb_path is not None else "",
        "box_center": [center[0], center[1], center[2]],
        "box_size": [box_size[0], box_size[1], box_size[2]],
        "box_source": "manual",
        "selected_ligand": None,
        "protonated_check": {
            "atom_count": atom_count,
            "hydrogen_count": hydrogen_count,
            "hydrogen_ratio": hydrogen_ratio,
            "seems_protonated": protonated,
        },
    }

    setup_json = run_paths.output / "docking_setup.json"
    if targets:
        docking_setup = {"targets": targets}
    final_csv = run_pipeline(
        input_csv=input_for_run,
        receptor_path=receptor_path,
        docking_setup=docking_setup,
        runs_root=runs_root,
        run_id=args.run_id,
        run_vina=run_vina,
        vina_num_processors=vina_num_processors,
        vina_cpu_per_job=vina_cpu_per_job,
        vina_exhaustiveness=vina_exhaustiveness,
        vina_n_poses=vina_n_poses,
        vina_write_n_poses=vina_write_n_poses,
        vina_energy_range=vina_energy_range,
        vina_fallback_score=vina_fallback_score,
        vina_timeout_seconds=vina_timeout_seconds,
        vina_max_mw=vina_max_mw,
        vina_sf_name=vina_sf_name,
        vina_embed_seed=vina_embed_seed,
        vina_seed=vina_seed,
        vina_save_every=vina_save_every,
        run_boltz=args.run_boltz,
        boltz_max_molecules=boltz_max_molecules,
        boltz_vina_quantile=boltz_vina_quantile,
        boltz_conda_env=(boltz_conda_env or None),
        boltz_python_executable=(boltz_python_executable or None),
        affinity_cfg=affinity_cfg,
        boltz_gpu_ids=boltz_gpu_ids,
        boltz_requested_num_gpus=boltz_num_gpus,
        boltz_min_gpu_memory_mb=boltz_min_gpu_memory_mb,
        targets=targets,
        boltz_msa_mode=boltz_msa_mode,
        boltz_msa_cache_dir=boltz_msa_cache_dir,
        boltz_msa_path=boltz_msa_path,
        boltz_msa_server_url=boltz_msa_server_url,
    )

    print(f"Docking setup: {setup_json}")
    print(f"Pipeline finished. Results: {final_csv}")


if __name__ == "__main__":
    main()
