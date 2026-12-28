"""Audit C19 selector/private isolation without parsing sealed outcome values."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P39_ROOT = ROOT.parent / "p39_fresh_external_confirmation_v1"
if str(P39_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(P39_ROOT / "src"))

from scrive.firewall import assert_safe_selector_payload  # noqa: E402


MATERIALIZATION = (
    ROOT / "artifacts" / "firewalled_materialization_v3" / "receipt.json"
)
EXECUTION_LOCK = ROOT / "locks" / "execution_pipeline_lock_v1.json"
SELECTOR_ROOT = ROOT / "data" / "firewalled_v3"
PRIVATE_ROOT = ROOT / "data" / "private_outcomes_v3"
OUTPUT = ROOT / "artifacts" / "firewall_audit_v1"
POLICY = ROOT / "config" / "reference_label_resolution_v3.json"
CELLS_PER_ROLE = 8000
EXPECTED_SELECTOR_FILES = {
    "cell_metadata.tsv.gz",
    "reference_labels.tsv.gz",
    "reference_label_coverage.json",
    "feature_metadata.tsv.gz",
    "counts_data.npy",
    "counts_indices.npy",
    "counts_indptr.npy",
    "counts_shape.json",
    "selector_manifest.json",
}
EXPECTED_PRIVATE_FILES = {
    "query_population_outcomes.tsv.gz",
    "heldout_feature_metadata.tsv.gz",
    "heldout_query_counts_data.npy",
    "heldout_query_counts_indices.npy",
    "heldout_query_counts_indptr.npy",
    "heldout_query_counts_shape.json",
    "private_manifest.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(32 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def tsv_rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def verify_lock() -> dict[str, Any]:
    lock = read_json(EXECUTION_LOCK)
    if lock.get("decision") != (
        "P43_EXECUTION_PIPELINE_FROZEN_BEFORE_EXPRESSION_OR_LABEL_VALUE_ACCESS"
    ):
        raise RuntimeError("P43 execution pipeline lock changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = (ROOT / str(relative)).resolve()
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"execution-locked file changed: {relative}")
    return lock


def verify_manifest(root: Path, name: str) -> dict[str, Any]:
    manifest = read_json(root / name)
    for relative, expected in manifest["files"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"manifest hash mismatch: {path}")
    return manifest


def verify_csr(root: Path, prefix: str, shape: tuple[int, int]) -> int:
    metadata = read_json(root / f"{prefix}_shape.json")
    data = np.load(root / f"{prefix}_data.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(
        root / f"{prefix}_indices.npy", mmap_mode="r", allow_pickle=False
    )
    indptr = np.load(
        root / f"{prefix}_indptr.npy", mmap_mode="r", allow_pickle=False
    )
    if tuple(map(int, metadata["shape"])) != shape:
        raise RuntimeError(f"CSR shape mismatch: {root}/{prefix}")
    if len(data) != len(indices) or len(data) != int(metadata["stored_values"]):
        raise RuntimeError(f"CSR stored-value mismatch: {root}/{prefix}")
    if len(indptr) != shape[0] + 1 or int(indptr[0]) != 0:
        raise RuntimeError(f"CSR indptr mismatch: {root}/{prefix}")
    if np.any(np.diff(indptr) < 0) or int(indptr[-1]) != len(data):
        raise RuntimeError(f"CSR indptr is invalid: {root}/{prefix}")
    if len(indices) and (int(np.min(indices)) < 0 or int(np.max(indices)) >= shape[1]):
        raise RuntimeError(f"CSR column index is invalid: {root}/{prefix}")
    if np.any(~np.isfinite(data)) or np.any(data < 0):
        raise RuntimeError(f"CSR values are invalid: {root}/{prefix}")
    return len(data)


def audit_unit(unit_id: str) -> dict[str, object]:
    selector = SELECTOR_ROOT / unit_id
    private = PRIVATE_ROOT / unit_id
    if {path.name for path in selector.iterdir() if path.is_file()} != EXPECTED_SELECTOR_FILES:
        raise RuntimeError(f"unexpected selector file inventory: {unit_id}")
    if {path.name for path in private.iterdir() if path.is_file()} != EXPECTED_PRIVATE_FILES:
        raise RuntimeError(f"unexpected private file inventory: {unit_id}")
    selector_manifest = verify_manifest(selector, "selector_manifest.json")
    private_manifest = verify_manifest(private, "private_manifest.json")
    coverage = read_json(selector / "reference_label_coverage.json")
    assert_safe_selector_payload(selector_manifest)
    assert_safe_selector_payload(coverage)
    metadata = tsv_rows(selector / "cell_metadata.tsv.gz")
    reference = tsv_rows(selector / "reference_labels.tsv.gz")
    features = tsv_rows(selector / "feature_metadata.tsv.gz")
    if not metadata or list(metadata[0]) != [
        "analysis_row",
        "source_row",
        "cell_id",
        "donor_id",
        "role",
    ]:
        raise RuntimeError(f"unsafe selector metadata schema: {unit_id}")
    if not reference or list(reference[0]) != ["cell_id", "reference_node_id"]:
        raise RuntimeError(f"unsafe reference-label schema: {unit_id}")
    if not features or list(features[0]) != [
        "selector_feature_index",
        "source_feature_index",
        "feature_id",
        "partition",
    ]:
        raise RuntimeError(f"unsafe selector-feature schema: {unit_id}")
    if [int(row["analysis_row"]) for row in metadata] != list(range(len(metadata))):
        raise RuntimeError(f"analysis rows are not contiguous: {unit_id}")
    if len({row["cell_id"] for row in metadata}) != len(metadata):
        raise RuntimeError(f"selector cell identifiers are duplicated: {unit_id}")
    by_role = {
        role: [row for row in metadata if row["role"] == role]
        for role in ("reference", "calibration", "query")
    }
    if any(len(rows) != CELLS_PER_ROLE for rows in by_role.values()):
        raise RuntimeError(f"role cell count changed: {unit_id}")
    role_donors = {
        role: {row["donor_id"] for row in rows} for role, rows in by_role.items()
    }
    if any(
        role_donors[left] & role_donors[right]
        for left, right in (
            ("reference", "calibration"),
            ("reference", "query"),
            ("calibration", "query"),
        )
    ):
        raise RuntimeError(f"donor roles overlap: {unit_id}")
    reference_role = {row["cell_id"]: row for row in by_role["reference"]}
    reference_ids = {row["cell_id"] for row in reference}
    if not reference_ids.issubset(reference_role) or len(reference_ids) != len(reference):
        raise RuntimeError(f"reference labels are invalid: {unit_id}")
    if any(not row["reference_node_id"].startswith("CL:") for row in reference):
        raise RuntimeError(f"retained reference node is invalid: {unit_id}")
    classes = {row["reference_node_id"] for row in reference}
    donors = {reference_role[cell_id]["donor_id"] for cell_id in reference_ids}
    if not all(bool(value) for value in coverage["absolute_gate_checks"].values()):
        raise RuntimeError(f"reference applicability gate failed: {unit_id}")
    if (
        int(coverage["reference_role_cells"]) != CELLS_PER_ROLE
        or int(coverage["resolvable_reference_cells"]) != len(reference)
        or int(coverage["resolvable_reference_classes"]) != len(classes)
        or int(coverage["resolvable_reference_donors"]) != len(donors)
    ):
        raise RuntimeError(f"reference coverage receipt is inconsistent: {unit_id}")
    feature_ids = [row["feature_id"] for row in features]
    if len(feature_ids) != len(set(feature_ids)) or any(
        row["partition"] != "selector" for row in features
    ):
        raise RuntimeError(f"selector feature partition is invalid: {unit_id}")
    selector_nnz = verify_csr(selector, "counts", (3 * CELLS_PER_ROLE, len(features)))
    heldout = tsv_rows(private / "heldout_feature_metadata.tsv.gz")
    heldout_ids = [row["feature_id"] for row in heldout]
    if set(feature_ids) & set(heldout_ids) or any(
        row["partition"] != "heldout" for row in heldout
    ):
        raise RuntimeError(f"selector and heldout features are not isolated: {unit_id}")
    heldout_nnz = verify_csr(
        private, "heldout_query_counts", (CELLS_PER_ROLE, len(heldout))
    )
    if (
        int(private_manifest["selected_query_cells"]) != CELLS_PER_ROLE
        or private_manifest["release_status"] != "sealed_until_structural_go"
    ):
        raise RuntimeError(f"private release contract changed: {unit_id}")
    return {
        "unit_id": unit_id,
        "selector_cells": len(metadata),
        "reference_labeled_cells": len(reference),
        "reference_classes": len(classes),
        "reference_donors": len(donors),
        "query_cells": len(by_role["query"]),
        "selector_features": len(features),
        "heldout_features": len(heldout),
        "selector_stored_values": selector_nnz,
        "heldout_stored_values": heldout_nnz,
        "selector_manifest_sha256": sha256(selector / "selector_manifest.json"),
        "private_manifest_sha256": sha256(private / "private_manifest.json"),
    }


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit("firewall audit output exists; refusing to overwrite")
    lock = verify_lock()
    materialization = read_json(MATERIALIZATION)
    if materialization.get("decision") != (
        "FIREWALLED_C19_MATERIALIZATION_COMPLETE_AUDIT_REQUIRED"
    ):
        raise RuntimeError("C19 materialization receipt is not auditable")
    if materialization.get("query_outcome_release_authorized"):
        raise RuntimeError("materialization unexpectedly released query outcomes")
    expected_units = sorted(str(row["unit_id"]) for row in materialization["units"])
    if sorted(path.name for path in SELECTOR_ROOT.iterdir() if path.is_dir()) != expected_units:
        raise RuntimeError("selector unit inventory differs from receipt")
    if sorted(path.name for path in PRIVATE_ROOT.iterdir() if path.is_dir()) != expected_units:
        raise RuntimeError("private unit inventory differs from receipt")
    rows = [audit_unit(unit_id) for unit_id in expected_units]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "unit_audit.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "PASS_C19_FIREWALL_AUDIT_SELECTOR_EXECUTION_AUTHORIZED",
        "public_method_name": "scRIVE",
        "unit_count": len(rows),
        "all_selector_schemas_allowlisted": True,
        "all_role_counts_exact": True,
        "all_role_donors_disjoint": True,
        "all_reference_absolute_gates_pass": True,
        "all_feature_partitions_disjoint": True,
        "query_label_values_accessed": False,
        "private_outcome_values_parsed": False,
        "query_outcome_release_authorized": False,
        "selector_execution_authorized": True,
        "materialization_receipt_sha256": sha256(MATERIALIZATION),
        "execution_pipeline_lock_sha256": sha256(EXECUTION_LOCK),
        "reference_policy_sha256": sha256(POLICY),
        "unit_audit_sha256": sha256(OUTPUT / "unit_audit.tsv"),
        "auditor_sha256": sha256(Path(__file__).resolve()),
        "lock_file_count": len(lock["locked_file_hashes"]),
    }
    (OUTPUT / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
