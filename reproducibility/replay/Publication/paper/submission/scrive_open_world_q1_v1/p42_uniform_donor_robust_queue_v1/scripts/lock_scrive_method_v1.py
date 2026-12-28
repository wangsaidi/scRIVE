"""Freeze the selected scRIVE method before prospective external validation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
Q1 = ROOT.parent
P41 = Q1 / "p41_donor_robust_submodular_queue_v1"
P40 = Q1 / "p40_submodular_rare_queue_v1"
RESULT = ROOT / "artifacts" / "final_c04_development_search_v1"
OUTPUT = ROOT / "locks" / "scrive_method_lock_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_tsv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def relative(path: Path) -> str:
    return path.relative_to(Q1).as_posix()


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit("scRIVE method lock already exists")
    receipt = read_json(RESULT / "receipt.json")
    winner = read_json(RESULT / "winning_parameterization.json")
    registry = read_json(ROOT / "config" / "locked_method_registry_v1.json")
    if receipt.get("decision") != (
        "PROMOTE_P42_PARAMETERIZATION_TO_FRESH_EXTERNAL_VALIDATION"
    ):
        raise RuntimeError("development promotion decision is absent")
    expected = {
        "rarity_exponent": 0.0,
        "global_class_weight": 0.3,
        "donor_class_weight": 0.2,
    }
    for key, value in expected.items():
        if float(winner[key]) != value:
            raise RuntimeError(f"winner changed: {key}")
    if not abs(float(winner["facility_weight"]) - 0.5) <= 1e-12:
        raise RuntimeError("winner facility weight changed")
    if registry.get("public_method_name") != "scRIVE":
        raise RuntimeError("public method name changed")
    selected_id = str(receipt["selected_candidate_id"])
    gates = read_tsv_gz(RESULT / "shortlisted_decision_gate.tsv.gz")
    selected = next(row for row in gates if row["candidate_id"] == selected_id)
    required_true = (
        "aggregate_rare_superiority_pass",
        "aggregate_common_noninferiority_pass",
        "all_fold_rare_nonnegative",
        "all_fold_common_above_minus_0_02",
        "zero_pair_safety",
        "all_sequence_certificates_pass",
        "promotable",
    )
    if any(selected[key].lower() != "true" for key in required_true):
        raise RuntimeError("selected development gate no longer passes")

    fixed_files = (
        ROOT / "METHOD_SIMPLIFICATION_PROTOCOL.md",
        ROOT / "FINAL_DEVELOPMENT_PROTOCOL.md",
        ROOT / "METHOD_LOCK_PROTOCOL.md",
        ROOT / "config" / "locked_method_registry_v1.json",
        ROOT / "src" / "scrive_p42" / "__init__.py",
        ROOT / "src" / "scrive_p42" / "method.py",
        ROOT / "tests" / "test_locked_method.py",
        ROOT / "scripts" / "lock_scrive_method_v1.py",
        P41 / "METHOD_REDESIGN_PROTOCOL.md",
        P41 / "src" / "scrive_p41" / "__init__.py",
        P41 / "src" / "scrive_p41" / "donor_robust.py",
        P41 / "artifacts" / "c04_bounded_development_search_v1" / "receipt.json",
        P40 / "artifacts" / "c04_bounded_local_search_v1" / "receipt.json",
    )
    result_files = tuple(sorted(path for path in RESULT.rglob("*") if path.is_file()))
    all_files = (*fixed_files, *result_files)
    missing = [str(path) for path in all_files if not path.is_file()]
    if missing:
        raise RuntimeError(f"method-lock file is absent: {missing[0]}")
    hashes = {relative(path): sha256(path) for path in all_files}
    if len(hashes) != len(all_files):
        raise RuntimeError("method-lock file list contains duplicates")
    payload = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
        ),
        "public_method_name": "scRIVE",
        "selected_parameterization": {
            "facility_weight": 0.5,
            "global_class_weight": 0.3,
            "donor_class_weight": 0.2,
            "rarity_exponent": 0.0,
            "neighbor_count": 32,
        },
        "development_dataset": "C04",
        "independent_confirmation_claimed": False,
        "fresh_external_validation_required": True,
        "further_c04_tuning_permitted": False,
        "selected_development_gate": selected,
        "original_method_sha256": (
            "4d4f39d65407124f3e1335b06309114a05d2bd00f7f62439592b9f848caa242c"
        ),
        "locked_file_count": len(hashes),
        "locked_file_hashes": hashes,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"decision": payload["decision"], "files": len(hashes)}))


if __name__ == "__main__":
    main()
