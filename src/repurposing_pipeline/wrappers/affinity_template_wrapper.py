"""Generate Boltz affinity template from receptor PDB and pocket center."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json
import math
import os
import tempfile

import yaml

AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLU": "E",
    "GLN": "Q",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "CYX": "C",
    "CME": "C",
    "CSO": "C",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}


def _parse_atoms(pdb_lines: list[str]) -> list[tuple[str, int, str, str, tuple[float, float, float]]]:
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]] = []
    for line in pdb_lines:
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        chain = line[21].strip() or "A"
        resseq = int(line[22:26].strip())
        icode = line[26].strip()
        resname = line[17:20].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        atoms.append((chain, resseq, icode, resname, (x, y, z)))
    return atoms


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _residues_within_radius(
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]],
    center: tuple[float, float, float],
    radius: float,
) -> list[tuple[str, int, str, str, float]]:
    best: dict[tuple[str, int, str, str], float] = {}
    for chain, resseq, icode, resname, xyz in atoms:
        d = _distance(xyz, center)
        if d <= radius:
            key = (chain, resseq, icode, resname)
            best[key] = min(best.get(key, float("inf")), d)

    items = sorted(best.items(), key=lambda kv: kv[1])
    return [(chain, resseq, icode, resname, dmin) for (chain, resseq, icode, resname), dmin in items]


def _extract_sequence(
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]],
    chain_id: str,
) -> tuple[str, list[tuple[int, str, str]]]:
    """Backward-compatible sequence view of the canonical residue mapping."""
    sequence, unknown, _, _ = _extract_sequence_mapping(atoms, chain_id)
    return sequence, unknown


def _extract_sequence_mapping(
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]],
    chain_id: str,
) -> tuple[str, list[tuple[int, str, str]], dict[tuple[str, int, str], int], list[tuple[str, int, str, str]]]:
    """Return sequence and the exact PDB-identity to 1-based YAML-position map."""
    identities: dict[tuple[str, int, str], str] = {}
    for chain, resseq, icode, resname, _ in atoms:
        if chain != chain_id:
            continue
        key = (chain, resseq, icode)
        previous = identities.setdefault(key, resname)
        if previous != resname:
            raise ValueError(
                "Conflicting residue names for "
                f"{chain}:{resseq}{icode}: {previous} and {resname}"
            )
    ordered = [
        (chain, resseq, icode, resname)
        for (chain, resseq, icode), resname in identities.items()
    ]
    ordered.sort(key=lambda item: (item[1], item[2]))
    mapping = {
        (chain, resseq, icode): position
        for position, (chain, resseq, icode, _) in enumerate(ordered, 1)
    }
    sequence_chars: list[str] = []
    unknown: list[tuple[int, str, str]] = []
    for _, resseq, icode, resname in ordered:
        aa = AA3_TO_1.get(resname, "X")
        sequence_chars.append(aa)
        if aa == "X":
            unknown.append((resseq, icode, resname))
    return "".join(sequence_chars), unknown, mapping, ordered


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def build_affinity_template_from_pdb(
    pdb_path: Path,
    output_yaml: Path,
    center: tuple[float, float, float],
    radius: float = 8.0,
    chain_id: str = "A",
) -> dict[str, Any]:
    """Generate and overwrite Boltz affinity template YAML from receptor PDB."""
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    atoms = _parse_atoms(lines)
    if not atoms:
        raise ValueError(f"No atoms parsed from PDB: {pdb_path}")

    geometric_residues = _residues_within_radius(atoms=atoms, center=center, radius=radius)
    residues = [residue for residue in geometric_residues if residue[0] == chain_id]
    excluded_other_chains = [residue for residue in geometric_residues if residue[0] != chain_id]
    if not residues:
        raise ValueError("No residues found within radius for Boltz pocket constraints")

    sequence, unknown, residue_to_position, ordered_residues = _extract_sequence_mapping(
        atoms=atoms, chain_id=chain_id,
    )
    if not sequence:
        raise ValueError(f"Could not extract sequence for chain {chain_id}")

    contact_trace = []
    contacts = []
    for chain, resseq, icode, resname, distance in residues:
        identity = (chain, resseq, icode)
        if identity not in residue_to_position:
            raise ValueError(f"Pocket residue is absent from YAML sequence: {identity}")
        yaml_position = residue_to_position[identity]
        if not 1 <= yaml_position <= len(sequence):
            raise ValueError(f"Pocket YAML position is out of bounds: {yaml_position}")
        mapped = ordered_residues[yaml_position - 1]
        if mapped[:3] != identity or mapped[3] != resname:
            raise ValueError(
                f"Pocket mapping mismatch: selected={(chain, resseq, icode, resname)} "
                f"mapped={mapped}"
            )
        contact = [chain, yaml_position]
        contacts.append(contact)
        contact_trace.append({
            "chain": chain,
            "resseq": resseq,
            "insertion_code": icode,
            "resname": resname,
            "minimum_distance_angstrom": distance,
            "yaml_position": yaml_position,
            "yaml_contact": contact,
            "validated_exact_match": True,
        })

    data = {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": chain_id,
                    "sequence": sequence,
                    "msa": "empty",
                }
            },
            {
                "ligand": {
                    "id": "L",
                    "smiles": "C",
                }
            },
        ],
        "constraints": [
            {
                "pocket": {
                    "binder": "L",
                    "contacts": contacts,
                    "max_distance": 6,
                    "force": True,
                }
            }
        ],
        "properties": [
            {
                "affinity": {
                    "binder": "L",
                }
            }
        ],
    }

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with output_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)

    mapping_path = output_yaml.with_suffix(".residue_mapping.json")
    source_hash = hashlib.sha256(pdb_path.read_bytes()).hexdigest()
    trace = {
        "format": "boltz-residue-mapping-v1",
        "source_receptor": str(pdb_path.resolve()),
        "source_receptor_sha256": source_hash,
        "template": str(output_yaml.resolve()),
        "chain_id": chain_id,
        "center": list(center),
        "radius_angstrom": radius,
        "sequence_length": len(sequence),
        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        "residue_mapping": [
            {
                "chain": chain,
                "resseq": resseq,
                "insertion_code": icode,
                "resname": resname,
                "yaml_position": residue_to_position[(chain, resseq, icode)],
            }
            for chain, resseq, icode, resname in ordered_residues
        ],
        "contacts": contact_trace,
        "excluded_geometric_residues_from_other_chains": [
            {
                "chain": chain, "resseq": resseq, "insertion_code": icode,
                "resname": resname, "minimum_distance_angstrom": distance,
            }
            for chain, resseq, icode, resname, distance in excluded_other_chains
        ],
    }
    _atomic_json(mapping_path, trace)

    return {
        "contacts_count": len(contacts),
        "sequence_length": len(sequence),
        "unknown_residues": unknown,
        "contacts": contacts,
        "residue_mapping_path": str(mapping_path),
        "residue_mapping_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        "excluded_other_chain_contacts": len(excluded_other_chains),
    }
