"""Persistent, content-addressed MSA cache for Boltz protein inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Callable


MSA_CACHE_FORMAT = "boltz-colabfold-a3m-v1"
DEFAULT_MSA_SERVER_URL = "https://api.colabfold.com"


@dataclass(frozen=True)
class PreparedMSA:
    path: Path
    cache_key: str
    source: str
    elapsed_seconds: float


def normalize_protein_sequence(sequence: str) -> str:
    """Normalize and validate a protein sequence without changing its residues."""
    normalized = "".join(sequence.split()).upper()
    if not normalized or any(not ("A" <= char <= "Z") for char in normalized):
        raise ValueError("Protein sequence must contain only letters A-Z")
    return normalized


def msa_cache_key(sequence: str, server_url: str = DEFAULT_MSA_SERVER_URL) -> str:
    """Hash the exact sequence and all generation parameters that affect the MSA."""
    payload = {
        "format": MSA_CACHE_FORMAT,
        "sequence": normalize_protein_sequence(sequence),
        "server_url": server_url.rstrip("/"),
        "use_env": True,
        "use_filter": True,
        "use_pairing": False,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _a3m_query(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith((">", "#")):
            return "".join(char for char in line if not char.islower() and char != "-").upper()
    raise ValueError(f"MSA contains no aligned sequences: {path}")


def validate_msa(path: Path, sequence: str, metadata_path: Path | None = None) -> None:
    """Require the A3M query (and optional cache metadata) to match exactly."""
    expected = normalize_protein_sequence(sequence)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"MSA file is missing or empty: {path}")
    actual = _a3m_query(path)
    if actual != expected:
        raise ValueError(
            f"MSA query does not match protein sequence: {path} "
            f"(expected sha256={hashlib.sha256(expected.encode()).hexdigest()}, "
            f"actual sha256={hashlib.sha256(actual.encode()).hexdigest()})"
        )
    if metadata_path is not None:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sequence") != expected:
            raise ValueError(f"MSA metadata sequence mismatch: {metadata_path}")


def _default_fetcher(sequence: str, prefix: Path, server_url: str) -> str:
    # This fallback is primarily useful to library callers. Entry points use
    # subprocess_msa_fetcher() so downloads run with the configured Boltz env.
    src_dir = Path(__file__).resolve().parents[1]
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from boltz.data.msa.mmseqs2 import run_mmseqs2

    return run_mmseqs2(
        sequence,
        prefix=str(prefix),
        use_env=True,
        use_filter=True,
        use_pairing=False,
        host_url=server_url,
    )[0]


def subprocess_msa_fetcher(
    repo_root: Path,
    boltz_conda_env: str | None,
    boltz_python_executable: str | None,
) -> Callable[[str, Path, str], str]:
    """Build an MSA fetcher isolated from the repository-level ``boltz.py``.

    The helper imports the local ``src/boltz`` package while using the same
    Python/Conda environment selected for Boltz inference.
    """
    repo_root = repo_root.resolve()
    src_dir = repo_root / "src"
    if not (src_dir / "boltz" / "__init__.py").is_file():
        raise FileNotFoundError(f"Local Boltz package not found: {src_dir / 'boltz'}")
    if boltz_python_executable:
        python_command = [boltz_python_executable]
    elif boltz_conda_env:
        conda_bin = shutil.which("conda")
        if conda_bin is None:
            raise FileNotFoundError("conda executable not found for Boltz MSA preparation")
        python_command = [conda_bin, "run", "-n", boltz_conda_env, "python"]
    else:
        python_command = [sys.executable]

    script = (
        "from pathlib import Path; import sys; "
        "from boltz.data.msa.mmseqs2 import run_mmseqs2; "
        "result=run_mmseqs2(sys.argv[1], prefix=sys.argv[2], use_env=True, "
        "use_filter=True, use_pairing=False, host_url=sys.argv[3])[0]; "
        "Path(sys.argv[4]).write_text(result, encoding='utf-8')"
    )

    def fetch(sequence: str, prefix: Path, server_url: str) -> str:
        prefix.parent.mkdir(parents=True, exist_ok=True)
        output_path = prefix.parent / f"{prefix.name}.{os.getpid()}.result.a3m"
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(src_dir)] + ([existing_pythonpath] if existing_pythonpath else [])
        )
        command = python_command + [
            "-c", script, sequence, str(prefix), server_url, str(output_path),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=str(prefix.parent),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise RuntimeError(
                    f"Boltz MSA preparation failed with exit code {completed.returncode}: {detail}"
                )
            if not output_path.is_file():
                raise RuntimeError("Boltz MSA preparation returned no A3M output")
            return output_path.read_text(encoding="utf-8")
        finally:
            output_path.unlink(missing_ok=True)

    return fetch


def prepare_msa(
    sequence: str,
    cache_dir: Path,
    mode: str,
    local_path: Path | None = None,
    server_url: str = DEFAULT_MSA_SERVER_URL,
    fetcher: Callable[[str, Path, str], str] | None = None,
) -> PreparedMSA | None:
    """Resolve an empty/local/auto MSA before any GPU workers are started."""
    started = time.perf_counter()
    sequence = normalize_protein_sequence(sequence)
    if mode == "empty":
        return None
    if mode not in {"auto", "local"}:
        raise ValueError(f"Unsupported Boltz MSA mode: {mode}")

    key = msa_cache_key(sequence, server_url)
    if mode == "local":
        if local_path is None:
            raise ValueError("--boltz-msa-path is required in local mode")
        candidate = local_path / f"{key}.a3m" if local_path.is_dir() else local_path
        validate_msa(candidate, sequence)
        content_key = hashlib.sha256(candidate.read_bytes()).hexdigest()
        return PreparedMSA(candidate.resolve(), f"{key}-{content_key}", "local", time.perf_counter() - started)

    cache_dir.mkdir(parents=True, exist_ok=True)
    msa_path = cache_dir / f"{key}.a3m"
    metadata_path = cache_dir / f"{key}.json"
    if msa_path.exists() and metadata_path.exists():
        validate_msa(msa_path, sequence, metadata_path)
        return PreparedMSA(msa_path.resolve(), key, "reused", time.perf_counter() - started)

    lock_path = cache_dir / f"{key}.lock"
    lock_fd: int | None = None
    deadline = time.monotonic() + 1800
    while lock_fd is None:
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if msa_path.exists() and metadata_path.exists():
                validate_msa(msa_path, sequence, metadata_path)
                return PreparedMSA(msa_path.resolve(), key, "reused", time.perf_counter() - started)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for MSA cache lock: {lock_path}")
            time.sleep(1)

    try:
        # Recheck after taking the lock in case another process just completed it.
        if msa_path.exists() and metadata_path.exists():
            validate_msa(msa_path, sequence, metadata_path)
            return PreparedMSA(msa_path.resolve(), key, "reused", time.perf_counter() - started)
        a3m = (fetcher or _default_fetcher)(
            sequence, cache_dir / f".{key}.{os.getpid()}.download", server_url,
        )
        temporary = cache_dir / f".{key}.{os.getpid()}.a3m.tmp"
        temporary.write_text(a3m, encoding="utf-8")
        validate_msa(temporary, sequence)
        temporary.replace(msa_path)
        metadata = {
            "format": MSA_CACHE_FORMAT,
            "cache_key": key,
            "sequence": sequence,
            "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "server_url": server_url.rstrip("/"),
            "parameters": {"use_env": True, "use_filter": True, "use_pairing": False},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        metadata_tmp = cache_dir / f".{key}.{os.getpid()}.json.tmp"
        metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        metadata_tmp.replace(metadata_path)
        return PreparedMSA(msa_path.resolve(), key, "downloaded", time.perf_counter() - started)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        lock_path.unlink(missing_ok=True)


def protein_sequences(template: dict) -> list[str]:
    """Return unique protein sequences from a Boltz YAML payload."""
    sequences: list[str] = []
    for item in template.get("sequences", []):
        protein = item.get("protein") if isinstance(item, dict) else None
        if protein:
            sequence = normalize_protein_sequence(str(protein["sequence"]))
            if sequence not in sequences:
                sequences.append(sequence)
    if not sequences:
        raise ValueError("Boltz template contains no protein sequence")
    return sequences


def apply_msas(template: dict, paths_by_sequence: dict[str, Path] | None) -> None:
    """Set every protein entity to empty or to its validated local MSA path."""
    for item in template.get("sequences", []):
        protein = item.get("protein") if isinstance(item, dict) else None
        if protein:
            sequence = normalize_protein_sequence(str(protein["sequence"]))
            protein["msa"] = "empty" if paths_by_sequence is None else str(paths_by_sequence[sequence])
