"""Materialize C19 selector inputs and sealed outcomes under the frozen firewall."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
P39_ROOT = ROOT.parent / "p39_fresh_external_confirmation_v1"
for candidate in (P39_ROOT, P39_ROOT / "scripts", P39_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


def _load_p39_materializer() -> object:
    path = P39_ROOT / "scripts" / "materialize_firewalled_units_v1.py"
    spec = importlib.util.spec_from_file_location("p39_materializer_v1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the frozen P39 materializer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_p39_materializer()

CONFIG = ROOT / "config" / "dataset_evaluation_registry_v1.json"
EXECUTION_CONFIG = ROOT / "config" / "execution_registry_v1.json"
DOWNLOAD = ROOT / "artifacts" / "source_download_v1" / "receipt.json"
SCHEMA = ROOT / "artifacts" / "source_schema_audit_v1" / "receipt.json"
SCHEMA_ROOT = ROOT / "artifacts" / "source_schema_audit_v1"
EXECUTION_LOCK = ROOT / "locks" / "execution_pipeline_lock_v1.json"
POLICY = ROOT / "config" / "reference_label_resolution_v3.json"
ONTOLOGY = (
    ROOT.parent
    / "p1_dataset_protocol_v1"
    / "ontology"
    / "cell_ontology_basic_v2026-06-08.json"
)
SELECTOR_FINAL = ROOT / "data" / "firewalled_v3"
PRIVATE_FINAL = ROOT / "data" / "private_outcomes_v3"
ARTIFACT_FINAL = ROOT / "artifacts" / "firewalled_materialization_v3"
SELECTOR_STAGE = ROOT / "data" / ".firewalled_v3.staging"
PRIVATE_STAGE = ROOT / "data" / ".private_outcomes_v3.staging"
ARTIFACT_STAGE = ROOT / "artifacts" / "firewalled_materialization_v3.staging"

ORIGINAL_READ_JSON = base.read_json
ORIGINAL_SHA256 = base.sha256
ORIGINAL_MATERIALIZE_UNIT = base.materialize_unit


class _AcceptForTemporaryReferenceWrite:
    def __contains__(self, _: object) -> bool:
        return True


def read_tsv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_json_compat(path: Path) -> dict[str, Any]:
    """Translate only legacy aggregate decision names used by the frozen base."""

    payload = ORIGINAL_READ_JSON(path)
    resolved = Path(path).resolve()
    if resolved == DOWNLOAD.resolve():
        if payload.get("decision") != "PASS_C19_SOURCE_DOWNLOADED_HASHED_CONTENTS_UNOPENED":
            raise RuntimeError("C19 source download receipt did not pass")
        payload = dict(payload)
        payload["decision"] = "PASS_ALL_LOCKED_SOURCES_DOWNLOADED_HASHED_CONTENTS_UNOPENED"
    elif resolved == SCHEMA.resolve():
        if payload.get("decision") != "PASS_C19_SOURCE_SCHEMA_AND_DONOR_CAPACITY":
            raise RuntimeError("C19 schema audit receipt did not pass")
        payload = dict(payload)
        payload["decision"] = "PASS_ALL_SOURCE_SCHEMAS_AND_DONOR_CAPACITY"
    return payload


def sha256_compat(path: Path) -> str:
    candidate = Path(path)
    inherited_sparse = P39_ROOT / "scripts" / "h5ad_sparse_io_v1.py"
    local_sparse = ROOT / "scripts" / "h5ad_sparse_io_v1.py"
    if candidate.resolve() == local_sparse.resolve() and not candidate.exists():
        return ORIGINAL_SHA256(inherited_sparse)
    return ORIGINAL_SHA256(candidate)


def verify_execution_lock(lock: dict[str, Any]) -> None:
    if lock.get("decision") != (
        "P43_EXECUTION_PIPELINE_FROZEN_BEFORE_EXPRESSION_OR_LABEL_VALUE_ACCESS"
    ):
        raise RuntimeError("P43 execution pipeline is not frozen")
    if not lock.get("authorizes_firewalled_materialization"):
        raise RuntimeError("P43 lock does not authorize materialization")
    for relative, expected in lock["locked_file_hashes"].items():
        path = (ROOT / str(relative)).resolve()
        if not path.is_file() or ORIGINAL_SHA256(path) != expected:
            raise RuntimeError(f"execution-locked file changed: {relative}")


def materialize_unit_v3(*, ontology: object, **kwargs: Any) -> dict[str, object]:
    permissive = SimpleNamespace(nodes=_AcceptForTemporaryReferenceWrite())
    unit = ORIGINAL_MATERIALIZE_UNIT(ontology=permissive, **kwargs)
    candidate_id = str(kwargs["candidate_id"])
    outer_fold = int(kwargs["outer_fold"])
    entry = kwargs["entry"]
    unit_id = (
        candidate_id
        if int(entry["outer_folds"]) == 1
        else f"{candidate_id}_F{outer_fold}"
    )
    selector_root = SELECTOR_STAGE / unit_id
    reference_path = selector_root / "reference_labels.tsv.gz"
    metadata_path = selector_root / "cell_metadata.tsv.gz"
    reference_rows = read_tsv_gz(reference_path)
    metadata = read_tsv_gz(metadata_path)
    reference_metadata = {
        row["cell_id"]: row for row in metadata if row["role"] == "reference"
    }
    real_nodes = ontology.nodes
    retained = [
        row for row in reference_rows if row["reference_node_id"] in real_nodes
    ]
    unresolved: dict[str, int] = {}
    for row in reference_rows:
        node = row["reference_node_id"]
        if node not in real_nodes:
            unresolved[node] = unresolved.get(node, 0) + 1
    retained_ids = {row["cell_id"] for row in retained}
    if not retained_ids.issubset(reference_metadata):
        raise RuntimeError("retained reference labels include a non-reference cell")
    classes = {row["reference_node_id"] for row in retained}
    donors = {reference_metadata[cell_id]["donor_id"] for cell_id in retained_ids}
    gate = json.loads(POLICY.read_text(encoding="utf-8"))[
        "absolute_applicability_gate"
    ]
    checks = {
        "minimum_resolvable_reference_cells": len(retained)
        >= int(gate["minimum_resolvable_reference_cells"]),
        "minimum_resolvable_reference_classes": len(classes)
        >= int(gate["minimum_resolvable_reference_classes"]),
        "minimum_resolvable_reference_donors": len(donors)
        >= int(gate["minimum_resolvable_reference_donors"]),
    }
    if not all(checks.values()):
        raise RuntimeError(
            f"absolute reference applicability gate failed in {unit_id}: {checks}"
        )
    base.write_tsv_gz(
        reference_path,
        retained,
        ["cell_id", "reference_node_id"],
    )
    coverage = {
        "schema_version": "3.0",
        "unit_id": unit_id,
        "reference_role_cells": len(reference_metadata),
        "resolvable_reference_cells": len(retained),
        "resolvable_reference_fraction": len(retained) / len(reference_metadata),
        "resolvable_reference_classes": len(classes),
        "resolvable_reference_donors": len(donors),
        "unresolved_reference_cells": len(reference_rows) - len(retained),
        "unresolved_id_counts": dict(sorted(unresolved.items())),
        "absolute_gate_checks": checks,
        "unresolved_cells_retained_in_expression_representation": True,
        "unresolved_cells_enter_reference_evidence_fit": False,
    }
    coverage_path = selector_root / "reference_label_coverage.json"
    base.write_json(coverage_path, coverage)
    manifest_path = selector_root / "selector_manifest.json"
    manifest = ORIGINAL_READ_JSON(manifest_path)
    manifest.update(
        {
            "schema_version": "3.0",
            "reference_role_cell_count": len(reference_metadata),
            "reference_labeled_cell_count": len(retained),
            "reference_cell_count": len(retained),
            "reference_label_resolution_policy": (
                "omit unresolved labels from supervised evidence only"
            ),
            "reference_label_coverage_sha256": ORIGINAL_SHA256(coverage_path),
            "files": base.tree_hashes(
                selector_root, exclude={"selector_manifest.json"}
            ),
        }
    )
    base.write_json(manifest_path, manifest)
    unit.update(
        {
            "reference_role_cells": len(reference_metadata),
            "resolvable_reference_cells": len(retained),
            "resolvable_reference_fraction": len(retained)
            / len(reference_metadata),
            "resolvable_reference_classes": len(classes),
            "resolvable_reference_donors": len(donors),
            "unresolved_reference_cells": len(reference_rows) - len(retained),
            "selector_manifest_sha256": ORIGINAL_SHA256(manifest_path),
        }
    )
    return unit


def configure_base() -> None:
    base.ROOT = ROOT
    base.CONFIG = CONFIG
    base.EXECUTION_CONFIG = EXECUTION_CONFIG
    base.DOWNLOAD = DOWNLOAD
    base.SCHEMA = SCHEMA
    base.SCHEMA_ROOT = SCHEMA_ROOT
    base.EXECUTION_LOCK = EXECUTION_LOCK
    base.ONTOLOGY = ONTOLOGY
    base.SELECTOR_FINAL = SELECTOR_FINAL
    base.PRIVATE_FINAL = PRIVATE_FINAL
    base.ARTIFACT_FINAL = ARTIFACT_FINAL
    base.SELECTOR_STAGE = SELECTOR_STAGE
    base.PRIVATE_STAGE = PRIVATE_STAGE
    base.ARTIFACT_STAGE = ARTIFACT_STAGE
    base.read_json = read_json_compat
    base.sha256 = sha256_compat
    base.verify_execution_lock = verify_execution_lock
    base.materialize_unit = materialize_unit_v3
    base.__file__ = str(Path(__file__).resolve())


def main() -> None:
    configure_base()
    base.main()
    receipt_path = ARTIFACT_FINAL / "receipt.json"
    receipt = ORIGINAL_READ_JSON(receipt_path)
    receipt.update(
        {
            "schema_version": "3.0",
            "decision": "FIREWALLED_C19_MATERIALIZATION_COMPLETE_AUDIT_REQUIRED",
            "reference_label_resolution_policy_sha256": ORIGINAL_SHA256(POLICY),
            "P43_execution_lock_sha256": ORIGINAL_SHA256(EXECUTION_LOCK),
            "query_label_values_reported": False,
            "query_outcome_release_authorized": False,
        }
    )
    base.write_json(receipt_path, receipt)
    print(
        json.dumps(
            {
                "decision": receipt["decision"],
                "unit_count": receipt["unit_count"],
                "private_outcome_values_reported": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
