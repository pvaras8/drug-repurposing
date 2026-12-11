#!/usr/bin/env python3
"""Compare historical Boltz affinity predictions with a corrected-template run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any


OLD_AFFINITY = "dyrk1a_boltz_affinity_pred_value"
OLD_PROBABILITY = "dyrk1a_boltz_affinity_probability_binary"
NEW_AFFINITY = "boltz_affinity_pred_value"
NEW_PROBABILITY = "boltz_affinity_probability_binary"


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _boolean(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    mean_left = statistics.fmean(left)
    mean_right = statistics.fmean(right)
    numerator = sum((x - mean_left) * (y - mean_right) for x, y in zip(left, right))
    denominator = math.sqrt(
        sum((x - mean_left) ** 2 for x in left)
        * sum((y - mean_right) ** 2 for y in right)
    )
    return numerator / denominator if denominator else None


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = average_rank
        start = end
    return ranks


def _metrics(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "pearson": None, "spearman": None, "mae": None, "rmse": None}
    old = [pair[0] for pair in pairs]
    new = [pair[1] for pair in pairs]
    errors = [new_value - old_value for old_value, new_value in pairs]
    return {
        "n": len(pairs),
        "pearson": _pearson(old, new),
        "spearman": _pearson(_ranks(old), _ranks(new)),
        "mae": statistics.fmean(abs(error) for error in errors),
        "rmse": math.sqrt(statistics.fmean(error * error for error in errors)),
    }


def _read_unique(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "molecule_id" not in reader.fieldnames:
            raise ValueError(f"CSV must contain molecule_id: {path}")
        rows = list(reader)
    identifiers = [row["molecule_id"].strip() for row in rows]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"molecule_id values must be non-empty and unique: {path}")
    return list(reader.fieldnames), rows


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def compare(old_csv: Path, new_csv: Path, output_csv: Path, summary_json: Path) -> dict[str, Any]:
    old_fields, old_rows = _read_unique(old_csv)
    _, new_rows = _read_unique(new_csv)
    required_old = {"rank", OLD_AFFINITY, OLD_PROBABILITY}
    required_new = {NEW_AFFINITY, NEW_PROBABILITY, "boltz_status", "passes_usual_protocol"}
    if missing := required_old.difference(old_fields):
        raise ValueError(f"Historical CSV lacks columns: {sorted(missing)}")
    new_fields = set(new_rows[0]) if new_rows else set()
    if missing := required_new.difference(new_fields):
        raise ValueError(f"Corrected CSV lacks columns: {sorted(missing)}")

    new_by_id = {row["molecule_id"].strip(): row for row in new_rows}
    old_ids = {row["molecule_id"].strip() for row in old_rows}
    if set(new_by_id) != old_ids:
        raise ValueError(
            "Historical and corrected molecule_id sets differ: "
            f"missing_new={sorted(old_ids - set(new_by_id))}, "
            f"extra_new={sorted(set(new_by_id) - old_ids)}"
        )

    rows: list[dict[str, Any]] = []
    affinity_pairs: list[tuple[float, float]] = []
    probability_pairs: list[tuple[float, float]] = []
    for old in old_rows:
        molecule_id = old["molecule_id"].strip()
        new = new_by_id[molecule_id]
        old_affinity, new_affinity = _number(old[OLD_AFFINITY]), _number(new[NEW_AFFINITY])
        old_probability = _number(old[OLD_PROBABILITY])
        new_probability = _number(new[NEW_PROBABILITY])
        if old_affinity is not None and new_affinity is not None:
            affinity_pairs.append((old_affinity, new_affinity))
        if old_probability is not None and new_probability is not None:
            probability_pairs.append((old_probability, new_probability))
        old_rank, new_rank = _number(old["rank"]), _number(new.get("final_rank"))
        row = dict(old)
        row.update({
            "corrected_boltz_affinity_pred_value": new.get(NEW_AFFINITY, ""),
            "corrected_boltz_affinity_probability_binary": new.get(NEW_PROBABILITY, ""),
            "corrected_boltz_status": new.get("boltz_status", ""),
            "corrected_boltz_error": new.get("boltz_error", ""),
            "corrected_passes_usual_protocol": new.get("passes_usual_protocol", ""),
            "corrected_final_score": new.get("final_score", ""),
            "corrected_final_rank": new.get("final_rank", ""),
            "affinity_difference_new_minus_old": (
                new_affinity - old_affinity
                if old_affinity is not None and new_affinity is not None else ""
            ),
            "probability_difference_new_minus_old": (
                new_probability - old_probability
                if old_probability is not None and new_probability is not None else ""
            ),
            "rank_change_new_minus_old": (
                new_rank - old_rank if old_rank is not None and new_rank is not None else ""
            ),
        })
        rows.append(row)

    extra_fields = [
        "corrected_boltz_affinity_pred_value",
        "corrected_boltz_affinity_probability_binary",
        "corrected_boltz_status", "corrected_boltz_error",
        "corrected_passes_usual_protocol", "corrected_final_score", "corrected_final_rank",
        "affinity_difference_new_minus_old", "probability_difference_new_minus_old",
        "rank_change_new_minus_old",
    ]
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=old_fields + extra_fields)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(output_csv, buffer.getvalue())

    summary = {
        "historical_csv": str(old_csv.resolve()),
        "corrected_csv": str(new_csv.resolve()),
        "molecules": len(rows),
        "completed_corrected_predictions": sum(
            row["corrected_boltz_status"] == "completed" for row in rows
        ),
        "molecules_still_passing_usual_protocol": sum(
            _boolean(row["corrected_passes_usual_protocol"]) for row in rows
        ),
        "affinity_pred_value": _metrics(affinity_pairs),
        "affinity_probability_binary": _metrics(probability_pairs),
    }
    _atomic_text(summary_json, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-csv", type=Path, required=True)
    parser.add_argument("--new-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = compare(
        arguments.old_csv, arguments.new_csv, arguments.output_csv, arguments.summary_json,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
