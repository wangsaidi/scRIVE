"""Freeze the complete C19 execution pipeline before expression or label access."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P39_ROOT = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P42_ROOT = Q1_ROOT / "p42_uniform_donor_robust_queue_v1"
OUTPUT = ROOT / "locks" / "execution_pipeline_lock_v1.json"
DATASET_LOCK = ROOT / "locks" / "dataset_evaluation_lock_v1.json"
METHOD_LOCK = P42_ROOT / "locks" / "scrive_method_lock_v1.json"
SCHEMA_RECEIPT = ROOT / "artifacts" / "source_schema_audit_v1" / "receipt.json"
DOWNLOAD_RECEIPT = ROOT / "artifacts" / "source_download_v1" / "receipt.json"

P43_FILES = (
    ROOT / "EXECUTION_AND_OUTCOME_PROTOCOL.md",
    ROOT / "config" / "dataset_evaluation_registry_v1.json",
    ROOT / "config" / "execution_registry_v1.json",
    ROOT / "config" / "upstream_evidence_registry_v1.json",
    ROOT / "config" / "reference_label_resolution_v3.json",
    ROOT / "config" / "selector_execution_registry_v1.json",
    ROOT / "config" / "outcome_evaluation_registry_v1.json",
    ROOT / "scripts" / "materialize_c19_firewall_v3.py",
    ROOT / "scripts" / "audit_c19_firewall_v1.py",
    ROOT / "scripts" / "run_c19_label_free_selector_v1.py",
    ROOT / "scripts" / "audit_c19_label_free_structure_v1.py",
    ROOT / "scripts" / "run_c19_sealed_outcome_evaluation_v1.py",
    ROOT / "scripts" / "lock_c19_execution_pipeline_v1.py",
    ROOT / "tests" / "test_protocol_contract.py",
    ROOT / "tests" / "test_execution_contract.py",
    ROOT / "artifacts" / "source_download_v1" / "receipt.json",
    ROOT / "artifacts" / "source_download_v1" / "datasets" / "C19.json",
    ROOT / "artifacts" / "source_schema_audit_v1" / "receipt.json",
    ROOT / "artifacts" / "source_schema_audit_v1" / "datasets" / "C19.json",
    ROOT / "artifacts" / "source_schema_audit_v1" / "donor_schedule.tsv",
    ROOT / "artifacts" / "source_schema_audit_v1" / "role_capacity.tsv",
    ROOT
    / "artifacts"
    / "source_schema_audit_v1"
    / "feature_partitions"
    / "C19.tsv.gz",
    DATASET_LOCK,
)

P39_DEPENDENCIES = (
    P39_ROOT / "scripts" / "materialize_firewalled_units_v1.py",
    P39_ROOT / "scripts" / "h5ad_metadata_io_v1.py",
    P39_ROOT / "scripts" / "h5ad_sparse_io_v1.py",
    P39_ROOT / "scripts" / "run_label_free_selector_v1.py",
    P39_ROOT / "pipeline" / "scrive_execution_v1.py",
    P39_ROOT / "pipeline" / "selector_execution_v1.py",
    P39_ROOT / "pipeline" / "selector_execution_v3.py",
    P39_ROOT / "pipeline" / "outcome_evaluation_v1.py",
    *tuple(sorted((P39_ROOT / "src" / "scrive").glob("*.py"))),
    *tuple(sorted((P39_ROOT / "src" / "scrive_open").glob("*.py"))),
)

ONTOLOGY_FILES = (
    Q1_ROOT
    / "p1_dataset_protocol_v1"
    / "ontology"
    / "cell_ontology_basic_v2026-06-08.json",
    Q1_ROOT
    / "p1_dataset_protocol_v1"
    / "ontology"
    / "cell_ontology_lock.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    return Path(os.path.relpath(path.resolve(), ROOT.resolve())).as_posix()


def verify_dataset_lock() -> dict[str, Any]:
    lock = read_json(DATASET_LOCK)
    if lock.get("decision") != (
        "C19_DATASET_AND_EVALUATION_PROTOCOL_FROZEN_BEFORE_H5AD_ACCESS"
    ):
        raise RuntimeError("C19 dataset/evaluation lock changed")
    if lock.get("expression_accessed") or lock.get("label_values_accessed"):
        raise RuntimeError("dataset lock does not preserve value blinding")
    for name, expected in lock["locked_file_hashes"].items():
        path = Q1_ROOT / str(name)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"dataset-locked file changed: {name}")
    return lock


def verify_method_lock() -> dict[str, Any]:
    lock = read_json(METHOD_LOCK)
    if lock.get("decision") != (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    ):
        raise RuntimeError("P42 method lock changed")
    for name, expected in lock["locked_file_hashes"].items():
        path = Q1_ROOT / str(name)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"method-locked file changed: {name}")
    return lock


def assert_prevalue_state() -> tuple[dict[str, Any], dict[str, Any]]:
    schema = read_json(SCHEMA_RECEIPT)
    download = read_json(DOWNLOAD_RECEIPT)
    if schema.get("decision") != "PASS_C19_SOURCE_SCHEMA_AND_DONOR_CAPACITY":
        raise RuntimeError("C19 schema audit did not pass")
    if schema.get("expression_values_accessed") is not False:
        raise RuntimeError("expression values were accessed before execution lock")
    if schema.get("author_label_values_accessed") is not False:
        raise RuntimeError("author-label values were accessed before execution lock")
    if schema.get("query_outcomes_accessed") is not False:
        raise RuntimeError("query outcomes were accessed before execution lock")
    if download.get("decision") != "PASS_C19_SOURCE_DOWNLOADED_HASHED_CONTENTS_UNOPENED":
        raise RuntimeError("C19 source download did not pass")
    if download.get("expression_accessed") or download.get("query_outcomes_accessed"):
        raise RuntimeError("source receipt does not preserve value blinding")
    forbidden = (
        ROOT / "data" / "firewalled_v3",
        ROOT / "data" / "private_outcomes_v3",
        ROOT / "data" / "selector_plans_v1",
        ROOT / "artifacts" / "firewalled_materialization_v3",
        ROOT / "artifacts" / "firewall_audit_v1",
        ROOT / "artifacts" / "label_free_selector_execution_v1",
        ROOT / "artifacts" / "label_free_structural_audit_v1",
        ROOT / "artifacts" / "sealed_outcome_evaluation_v1",
    )
    existing = [str(path) for path in forbidden if path.exists()]
    if existing:
        raise RuntimeError(f"execution outputs exist before pipeline lock: {existing}")
    return schema, download


def passed_tests(output: str) -> int:
    matches = re.findall(r"(\d+) passed", output)
    if not matches:
        raise RuntimeError(f"pytest pass count is absent: {output}")
    return int(matches[-1])


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit("execution pipeline lock exists; refusing to overwrite")
    dataset = verify_dataset_lock()
    method = verify_method_lock()
    schema, download = assert_prevalue_state()
    files = (*P43_FILES, *P39_DEPENDENCIES, *ONTOLOGY_FILES, METHOD_LOCK)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise RuntimeError(f"pipeline-lock input is absent: {missing}")
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if tests.returncode != 0:
        raise RuntimeError(tests.stdout + tests.stderr)
    test_count = passed_tests(tests.stdout)
    locked = {
        relative(path): sha256(path)
        for path in sorted(set(files), key=lambda value: str(value))
    }
    payload = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "P43_EXECUTION_PIPELINE_FROZEN_BEFORE_EXPRESSION_OR_LABEL_VALUE_ACCESS"
        ),
        "public_method_name": "scRIVE",
        "dataset_id": "C19",
        "expression_values_accessed_before_lock": False,
        "author_label_values_accessed_before_lock": False,
        "query_outcomes_accessed_before_lock": False,
        "source_schema_only_access_before_lock": True,
        "dataset_evaluation_lock_sha256": sha256(DATASET_LOCK),
        "P42_method_lock_sha256": sha256(METHOD_LOCK),
        "source_schema_receipt_sha256": sha256(SCHEMA_RECEIPT),
        "source_download_receipt_sha256": sha256(DOWNLOAD_RECEIPT),
        "source_h5ad_sha256": read_json(
            ROOT / "artifacts" / "source_download_v1" / "datasets" / "C19.json"
        )["sha256"],
        "dataset_lock_file_count": dataset["locked_file_count"],
        "method_lock_file_count": method["locked_file_count"],
        "pytest_stdout": tests.stdout.strip(),
        "test_count": test_count,
        "locked_file_count": len(locked),
        "locked_file_hashes": dict(sorted(locked.items())),
        "authorizes_firewalled_materialization": True,
        "authorizes_label_free_selector_after_firewall_audit": True,
        "authorizes_sealed_outcome_release_only_after_structural_go": True,
        "authorizes_post_release_method_or_threshold_change": False,
        "negative_evidence_retention_required": True,
        "schema_receipt_expression_flag": schema["expression_values_accessed"],
        "download_receipt_h5ad_opened": download["h5ad_opened"],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "test_count": test_count,
                "locked_file_count": len(locked),
                "execution_lock_sha256": sha256(OUTPUT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
