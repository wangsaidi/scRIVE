"""Lock C19 selection and evaluation before any H5AD access."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
Q1 = ROOT.parent
METHOD_LOCK = (
    Q1
    / "p42_uniform_donor_robust_queue_v1"
    / "locks"
    / "scrive_method_lock_v1.json"
)
OUTPUT = ROOT / "locks" / "dataset_evaluation_lock_v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit("C19 dataset/evaluation lock already exists")
    registry_path = ROOT / "config" / "dataset_evaluation_registry_v1.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    expected_method_hash = registry["method_lock"]["sha256"]
    if sha256(METHOD_LOCK) != expected_method_hash:
        raise RuntimeError("locked scRIVE method changed")
    method = json.loads(METHOD_LOCK.read_text(encoding="utf-8"))
    if method.get("decision") != (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    ):
        raise RuntimeError("scRIVE method lock decision is absent")
    dataset = registry["datasets"]["C19"]
    if dataset["dataset_version_id"] != "072148e6-b563-44cf-a1b2-8162fa4b107c":
        raise RuntimeError("C19 version changed")
    if registry["evaluation"]["primary_comparator"] != "FacilityLocation":
        raise RuntimeError("primary comparator changed")
    locked = (
        ROOT / "DATASET_SELECTION_PROTOCOL.md",
        ROOT / "METADATA_CANDIDATE_SCREEN.tsv",
        ROOT / "EXTERNAL_VALIDATION_PROTOCOL.md",
        registry_path,
        ROOT / "tests" / "test_protocol_contract.py",
        ROOT / "scripts" / "lock_dataset_evaluation_v1.py",
        METHOD_LOCK,
    )
    hashes = {
        (
            path.relative_to(Q1).as_posix()
            if Q1 in path.parents
            else str(path)
        ): sha256(path)
        for path in locked
    }
    payload = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "C19_DATASET_AND_EVALUATION_PROTOCOL_FROZEN_BEFORE_H5AD_ACCESS",
        "public_method_name": "scRIVE",
        "dataset_id": "C19",
        "dataset_version_id": dataset["dataset_version_id"],
        "h5ad_downloaded": False,
        "h5ad_opened": False,
        "expression_accessed": False,
        "label_values_accessed": False,
        "query_outcomes_accessed": False,
        "replacement_dataset_permitted": False,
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
