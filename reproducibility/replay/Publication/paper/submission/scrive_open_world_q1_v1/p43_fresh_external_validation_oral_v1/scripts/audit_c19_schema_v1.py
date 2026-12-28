"""Audit C19 schema, donor capacity, and feature partition without outcomes."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
Q1 = ROOT.parent
P39 = Q1 / "p39_fresh_external_confirmation_v1"
BASE_PATH = P39 / "scripts" / "audit_source_schemas_v1.py"
if str(P39 / "scripts") not in sys.path:
    sys.path.insert(0, str(P39 / "scripts"))
spec = importlib.util.spec_from_file_location("p39_schema_base", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load frozen schema-audit implementation")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


CONFIG = ROOT / "config" / "dataset_evaluation_registry_v1.json"
LOCK = ROOT / "locks" / "dataset_evaluation_lock_v1.json"
METHOD_LOCK = (
    Q1
    / "p42_uniform_donor_robust_queue_v1"
    / "locks"
    / "scrive_method_lock_v1.json"
)
DOWNLOAD = ROOT / "artifacts" / "source_download_v1" / "receipt.json"
STAGE = ROOT / "artifacts" / "source_schema_audit_v1.staging"
OUTPUT = ROOT / "artifacts" / "source_schema_audit_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(32 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("C19 schema-audit output already exists")
    lock = read_json(LOCK)
    download = read_json(DOWNLOAD)
    method_lock = read_json(METHOD_LOCK)
    if lock.get("decision") != (
        "C19_DATASET_AND_EVALUATION_PROTOCOL_FROZEN_BEFORE_H5AD_ACCESS"
    ):
        raise RuntimeError("C19 dataset/evaluation lock is absent")
    if download.get("decision") != (
        "PASS_C19_SOURCE_DOWNLOADED_HASHED_CONTENTS_UNOPENED"
    ):
        raise RuntimeError("C19 source download is absent")
    if method_lock.get("decision") != (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    ):
        raise RuntimeError("scRIVE method lock is absent")
    for relative, expected in lock["locked_file_hashes"].items():
        path = Q1 / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"locked file changed: {relative}")
    config = read_json(CONFIG)
    STAGE.mkdir(parents=True, exist_ok=False)
    (STAGE / "datasets").mkdir()
    (STAGE / "feature_partitions").mkdir()
    schedules: list[dict[str, object]] = []
    capacities: list[dict[str, object]] = []
    artifacts: list[Path] = []
    try:
        base.ROOT = ROOT
        for candidate_id, entry in sorted(config["datasets"].items()):
            source_receipt_path = (
                ROOT
                / "artifacts"
                / "source_download_v1"
                / "datasets"
                / f"{candidate_id}.json"
            )
            source_receipt = read_json(source_receipt_path)
            audit, schedule, capacity, features = base.audit_one(
                candidate_id, entry, source_receipt, config
            )
            audit_path = STAGE / "datasets" / f"{candidate_id}.json"
            audit_path.write_text(
                json.dumps(audit, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            feature_path = STAGE / "feature_partitions" / f"{candidate_id}.tsv.gz"
            with gzip.open(feature_path, "wt", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(features[0]), delimiter="\t"
                )
                writer.writeheader()
                writer.writerows(features)
            artifacts.extend((audit_path, feature_path))
            schedules.extend(schedule)
            capacities.extend(capacity)
        schedule_path = STAGE / "donor_schedule.tsv"
        capacity_path = STAGE / "role_capacity.tsv"
        write_tsv(schedule_path, schedules)
        write_tsv(capacity_path, capacities)
        artifacts.extend((schedule_path, capacity_path))
        receipt = {
            "schema_version": "1.0",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "decision": "PASS_C19_SOURCE_SCHEMA_AND_DONOR_CAPACITY",
            "public_method_name": "scRIVE",
            "dataset_count": 1,
            "execution_unit_count": 4,
            "h5ad_opened": True,
            "author_label_values_accessed": False,
            "expression_values_accessed": False,
            "query_outcomes_accessed": False,
            "authorizes_locked_execution_pipeline_build": True,
            "dataset_registry_sha256": sha256(CONFIG),
            "dataset_evaluation_lock_sha256": sha256(LOCK),
            "method_lock_sha256": sha256(METHOD_LOCK),
            "source_download_receipt_sha256": sha256(DOWNLOAD),
            "schema_audit_script_sha256": sha256(Path(__file__).resolve()),
            "frozen_schema_implementation_sha256": sha256(BASE_PATH),
            "artifact_hashes": {
                path.relative_to(STAGE).as_posix(): sha256(path)
                for path in sorted(artifacts)
            },
        }
        (STAGE / "receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        STAGE.replace(OUTPUT)
        print(json.dumps(receipt, indent=2, sort_keys=True))
    except BaseException as error:
        (STAGE / "failure_receipt.json").write_text(
            json.dumps(
                {
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "decision": "C19_SCHEMA_OR_CAPACITY_FAILURE_RETAINED",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "author_label_values_accessed": False,
                    "expression_values_accessed": False,
                    "query_outcomes_accessed": False,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
