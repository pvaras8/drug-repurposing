import json
from pathlib import Path

import pytest
import yaml

from repurposing_pipeline.wrappers.affinity_template_wrapper import (
    build_affinity_template_from_pdb,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("receptor", "filename", "center", "raw_contacts", "expected_contacts", "previously_correct"),
    [
        ("1A2G", "1A2G", (-5.4, 56.13, 112.23),
         [175, 48, 51, 191, 52, 232, 174, 180, 177, 179, 172, 235, 47, 44, 145],
         [172, 45, 48, 188, 49, 229, 171, 177, 174, 176, 169, 232, 44, 41, 142], False),
        ("3CH4", "3CH4", (9.60, 6.17, 8.82),
         [105, 49, 106, 79, 149, 46, 72, 103, 45, 71, 75, 86, 109, 50, 47, 68, 76, 104],
         [105, 49, 106, 79, 149, 46, 72, 103, 45, 71, 75, 86, 109, 50, 47, 68, 76, 104], True),
        ("4AH6", "4AH6", (17.52153806290905, 16.46519307167401, 74.50394195781394),
         [461, 501, 203, 201, 460, 206, 239, 541, 200, 497, 462, 498, 485, 499, 181, 241, 202, 204],
         [461, 501, 203, 201, 460, 206, 239, 541, 200, 497, 462, 498, 485, 499, 181, 241, 202, 204], True),
        ("5AAN", "5AAN", (-6.574, -11.344, 19.492),
         [183, 184, 185, 182, 100, 92, 179, 180, 93, 181, 91],
         [181, 182, 183, 180, 98, 90, 177, 178, 91, 179, 89], False),
        ("5TOL", "5tol", (-26.26, 51.32, 21.93),
         [278, 78, 80, 279, 166, 276, 119, 83, 277, 163, 280, 156, 82, 79, 158, 61, 60, 81],
         [217, 33, 35, 218, 118, 215, 72, 38, 216, 115, 219, 108, 37, 34, 110, 16, 15, 36], False),
        ("6EIF", "6eif", (7.80, 17.01, -47.09),
         [294, 165, 173, 242, 186, 241, 244, 306, 240, 166, 243, 291, 239, 174, 238],
         [160, 31, 39, 108, 52, 107, 110, 172, 106, 32, 109, 157, 105, 40, 104], False),
        ("6PCF", "6PCF", (-10.419405803586793, 21.4501719992427, 7.01663),
         [50, 49, 51, 53, 52, 54, 48, 47, 46, 18, 55, 38, 56, 45, 14, 35, 57],
         [50, 49, 51, 53, 52, 54, 48, 47, 46, 18, 55, 38, 56, 45, 14, 35, 57], True),
        ("7Q1P", "7q1p", (18.44, 42.10, 43.10),
         [329, 438, 332, 116, 117, 285, 120, 328, 198, 82, 286, 115, 398, 119, 70],
         [327, 436, 330, 114, 115, 283, 118, 326, 196, 80, 284, 113, 396, 117, 68], False),
        ("8PPR", "8PPR", (234.03756720126717, 234.43698088473084, 323.2507926640927),
         [140, 143], [140, 143], True),
    ],
)
def test_real_receptor_contact_mapping_regression(
    tmp_path: Path,
    receptor: str,
    filename: str,
    center: tuple[float, float, float],
    raw_contacts: list[int],
    expected_contacts: list[int],
    previously_correct: bool,
) -> None:
    receptor_path = REPO_ROOT / "pdbs" / f"{filename}_receptor_prepared.pdbqt"
    output = tmp_path / f"{receptor}.yaml"
    summary = build_affinity_template_from_pdb(receptor_path, output, center)
    template = yaml.safe_load(output.read_text())
    contacts = template["constraints"][0]["pocket"]["contacts"]
    assert contacts == [["A", position] for position in expected_contacts]
    assert summary["contacts"] == contacts
    assert (raw_contacts == expected_contacts) is previously_correct

    trace = json.loads(output.with_suffix(".residue_mapping.json").read_text())
    assert trace["contacts"]
    assert [item["resseq"] for item in trace["contacts"]] == raw_contacts
    assert [item["yaml_position"] for item in trace["contacts"]] == expected_contacts
    assert all(item["validated_exact_match"] for item in trace["contacts"])
    assert all(1 <= item["yaml_position"] <= summary["sequence_length"] for item in trace["contacts"])


def test_mapping_handles_insertions_and_excludes_other_chains(tmp_path: Path) -> None:
    def atom(serial: int, name: str, residue: str, chain: str, number: int,
             insertion: str, x: float) -> str:
        return (
            f"ATOM  {serial:5d} {name:^4s} {residue:>3s} {chain}{number:4d}{insertion:1s}   "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
        )

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(
        atom(1, "CA", "ALA", "A", 10, "", 0.0)
        + atom(2, "CA", "GLY", "A", 10, "A", 1.0)
        + atom(3, "CA", "SER", "A", 12, "", 2.0)
        + atom(4, "CA", "THR", "B", 1, "", 0.0),
        encoding="utf-8",
    )
    output = tmp_path / "template.yaml"
    summary = build_affinity_template_from_pdb(receptor, output, (0.0, 0.0, 0.0))
    assert summary["contacts"] == [["A", 1], ["A", 2], ["A", 3]]
    assert summary["excluded_other_chain_contacts"] == 1
