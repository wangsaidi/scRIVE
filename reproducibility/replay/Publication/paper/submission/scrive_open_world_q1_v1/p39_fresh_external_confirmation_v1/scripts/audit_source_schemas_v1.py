"""Audit H5AD schemas and donor capacity without labels or expression values."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from h5ad_metadata_io_v1 import (  # noqa: E402
    dataframe_index_key,
    matrix_schema,
    nonmissing_strings,
    read_encoded_array,
    resolve_first_key,
)


CONFIG = ROOT / "config" / "dataset_registry_v1.json"
DONOR_POLICY = ROOT / "config" / "donor_block_assignment_v2.json"
DATASET_LOCK = ROOT / "artifacts" / "dataset_protocol_lock_v1" / "receipt.json"
METHOD_LOCK = ROOT / "artifacts" / "method_benchmark_lock_v1" / "receipt.json"
EXECUTION_LOCK = ROOT / "artifacts" / "execution_contract_lock_v1" / "receipt.json"
DOWNLOAD = ROOT / "artifacts" / "source_download_v1" / "receipt.json"
STAGING = ROOT / "artifacts" / "source_schema_audit_v1.staging"
FINAL = ROOT / "artifacts" / "source_schema_audit_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(32 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_order(seed: str, candidate_id: str, values: set[str]) -> list[str]:
    return sorted(
        values,
        key=lambda value: (
            hashlib.sha256(
                f"{seed}|{candidate_id}|{value}".encode("utf-8")
            ).hexdigest(),
            value,
        ),
    )


def feature_partition(seed: str, candidate_id: str, feature_id: str) -> str:
    value = int.from_bytes(
        hashlib.sha256(
            f"{seed}|{candidate_id}|{feature_id}".encode("utf-8")
        ).digest()[:8],
        byteorder="big",
    )
    return "heldout" if value < (2**64) // 10 else "selector"


def donor_schedule(
    candidate_id: str,
    donors: tuple[str, ...],
    outer_folds: int,
    seed: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if outer_folds not in {1, 4}:
        raise ValueError("capacity-balanced schedule supports one or four outer folds")
    counts = Counter(donors)
    if len(counts) < 4:
        raise ValueError("at least four donors are required for four donor blocks")
    allocation_order = sorted(
        counts,
        key=lambda donor: (
            -counts[donor],
            hashlib.sha256(
                f"{seed}|{candidate_id}|{donor}".encode("utf-8")
            ).hexdigest(),
            donor,
        ),
    )
    block_totals = [0, 0, 0, 0]
    block: dict[str, int] = {}
    for donor in allocation_order:
        block_index = min(range(4), key=lambda index: (block_totals[index], index))
        block[donor] = block_index + 1
        block_totals[block_index] += counts[donor]
    ordered = stable_order(seed, candidate_id, set(counts))
    schedule: list[dict[str, object]] = []
    capacities: list[dict[str, object]] = []
    folds = range(1, outer_folds + 1)
    for fold in folds:
        query_block = 1 if outer_folds == 1 else fold
        calibration_block = 2 if outer_folds == 1 else fold % 4 + 1
        role_by_block = {
            current: (
                "query"
                if current == query_block
                else "calibration"
                if current == calibration_block
                else "reference"
            )
            for current in range(1, 5)
        }
        for donor in ordered:
            schedule.append(
                {
                    "candidate_id": candidate_id,
                    "outer_fold": fold,
                    "donor_id": donor,
                    "donor_block": block[donor],
                    "role": role_by_block[block[donor]],
                    "source_cells": counts[donor],
                    "donor_assignment_policy": "deterministic_lpt_whole_donor",
                }
            )
        for role in ("reference", "calibration", "query"):
            role_donors = [
                donor for donor in ordered if role_by_block[block[donor]] == role
            ]
            capacities.append(
                {
                    "candidate_id": candidate_id,
                    "outer_fold": fold,
                    "role": role,
                    "donor_count": len(role_donors),
                    "available_cells": sum(counts[donor] for donor in role_donors),
                    "donor_blocks": ",".join(
                        map(str, sorted({block[donor] for donor in role_donors}))
                    ),
                    "donor_assignment_policy": "deterministic_lpt_whole_donor",
                }
            )
    return schedule, capacities


def audit_one(
    candidate_id: str,
    entry: dict[str, Any],
    source_receipt: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    source = ROOT / source_receipt["relative_path"]
    if source.stat().st_size != int(entry["expected_bytes"]):
        raise RuntimeError(f"source byte count changed for {candidate_id}")
    observed_sha = sha256(source)
    if observed_sha != source_receipt["sha256"]:
        raise RuntimeError(f"source SHA-256 changed for {candidate_id}")
    accessed: list[str] = []
    with h5py.File(source, "r") as handle:
        required_roots = {"obs", "raw"}
        if not required_roots.issubset(handle.keys()) or "X" not in handle["raw"]:
            raise RuntimeError(f"required obs/raw/raw.X structure is absent for {candidate_id}")
        obs = handle["obs"]
        raw_var = handle["raw"]["var"]
        obs_index = dataframe_index_key(obs)
        var_index = dataframe_index_key(raw_var)
        donor_key = resolve_first_key(obs, list(entry["donor_key_priority"]))
        author_key = resolve_first_key(obs, list(entry["author_label_key_priority"]))
        for key in (entry["canonical_label_key"], entry["canonical_ontology_key"]):
            if key not in obs:
                raise RuntimeError(f"required canonical field is absent: {candidate_id}/{key}")
        cell_ids = nonmissing_strings(read_encoded_array(obs, obs_index), "cell_id")
        donor_ids = nonmissing_strings(read_encoded_array(obs, donor_key), "donor_id")
        feature_ids = nonmissing_strings(
            read_encoded_array(raw_var, var_index), "feature_id"
        )
        accessed.extend(
            [f"obs/{obs_index}", f"obs/{donor_key}", f"raw/var/{var_index}"]
        )
        schema = matrix_schema(handle["raw"]["X"])
        accessed.append("raw/X:structure_only")
        obs_keys = sorted(map(str, obs.keys()))
    if len(cell_ids) != int(entry["expected_cells"]):
        raise RuntimeError(f"cell count differs from registry for {candidate_id}")
    if len(donor_ids) != len(cell_ids):
        raise RuntimeError(f"donor vector length differs from cells for {candidate_id}")
    if len(set(cell_ids)) != len(cell_ids):
        raise RuntimeError(f"cell identifiers are duplicated for {candidate_id}")
    if len(set(feature_ids)) != len(feature_ids):
        raise RuntimeError(f"raw feature identifiers are duplicated for {candidate_id}")
    if schema["shape"] != [len(cell_ids), len(feature_ids)]:
        raise RuntimeError(f"raw matrix shape is inconsistent for {candidate_id}")
    observed_donors = len(set(donor_ids))
    if observed_donors != int(entry["registered_donors"]):
        raise RuntimeError(
            f"donor count differs for {candidate_id}: "
            f"{observed_donors} != {entry['registered_donors']}"
        )
    schedule, capacities = donor_schedule(
        candidate_id,
        donor_ids,
        int(entry["outer_folds"]),
        str(config["cohort"]["donor_order_seed"]),
    )
    required_cells = int(config["cohort"]["cells_per_role"])
    for row in capacities:
        row["required_cells"] = required_cells
        row["capacity_margin_cells"] = int(row["available_cells"]) - required_cells
    capacity_pass = all(int(row["available_cells"]) >= required_cells for row in capacities)
    if not capacity_pass:
        raise RuntimeError(f"one or more role capacities fail for {candidate_id}")
    features = [
        {
            "candidate_id": candidate_id,
            "feature_index": index,
            "feature_id": feature_id,
            "partition": feature_partition(
                str(config["cohort"]["feature_holdout_seed"]),
                candidate_id,
                feature_id,
            ),
        }
        for index, feature_id in enumerate(feature_ids)
    ]
    selector_count = sum(row["partition"] == "selector" for row in features)
    heldout_count = len(features) - selector_count
    if selector_count < 1000 or heldout_count < 100:
        raise RuntimeError(f"feature partition is too small for {candidate_id}")
    audit = {
        "schema_version": "2.0",
        "candidate_id": candidate_id,
        "decision": "PASS_SOURCE_SCHEMA_AND_DONOR_CAPACITY",
        "source_relative_path": source.relative_to(ROOT).as_posix(),
        "source_sha256": observed_sha,
        "cell_count": len(cell_ids),
        "donor_count": observed_donors,
        "feature_count": len(feature_ids),
        "selector_feature_count": selector_count,
        "heldout_feature_count": heldout_count,
        "outer_folds": int(entry["outer_folds"]),
        "execution_units": int(entry["outer_folds"]),
        "donor_assignment_policy": "deterministic_lpt_whole_donor",
        "whole_donor_assignment": True,
        "minimum_role_capacity_cells": min(
            int(row["available_cells"]) for row in capacities
        ),
        "required_cells_per_role": required_cells,
        "obs_index_key": obs_index,
        "donor_key": donor_key,
        "author_label_key_present": author_key,
        "author_label_values_accessed": False,
        "canonical_label_key_present": entry["canonical_label_key"],
        "canonical_ontology_key_present": entry["canonical_ontology_key"],
        "raw_matrix_schema": schema,
        "obs_keys_sha256": hashlib.sha256(
            json.dumps(obs_keys, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "accessed_paths": accessed,
        "expression_values_accessed": False,
        "query_outcomes_accessed": False,
    }
    return audit, schedule, capacities, features


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if FINAL.exists() or STAGING.exists():
        raise SystemExit("source schema audit output exists; refusing to overwrite")
    config = read_json(CONFIG)
    dataset_lock = read_json(DATASET_LOCK)
    method_lock = read_json(METHOD_LOCK)
    execution_lock = read_json(EXECUTION_LOCK)
    download = read_json(DOWNLOAD)
    if dataset_lock.get("decision") != "P39_C04_PROTOCOL_AND_SOURCE_IDENTITY_LOCKED":
        raise RuntimeError("dataset protocol lock is invalid")
    if method_lock.get("decision") != "SCRIVE_METHOD_COMPARATORS_METRICS_AND_STATISTICS_FROZEN":
        raise RuntimeError("method benchmark lock is invalid")
    if execution_lock.get("decision") != (
        "SCRIVE_EXECUTION_CONTRACT_FROZEN_BEFORE_EXPRESSION_ACCESS"
    ):
        raise RuntimeError("execution contract is invalid")
    if execution_lock.get("authorizes_schema_audit") is not True:
        raise RuntimeError("execution contract does not authorize schema audit")
    if not method_lock.get("authorizes_h5ad_schema_open_after_source_download_pass"):
        raise RuntimeError("method lock does not authorize schema access")
    if download.get("decision") != "PASS_ALL_LOCKED_SOURCES_DOWNLOADED_HASHED_CONTENTS_UNOPENED":
        raise RuntimeError("all locked source downloads have not passed")
    expected_config_hash = dataset_lock["locked_files"]["config/dataset_registry_v1.json"]
    if sha256(CONFIG) != expected_config_hash:
        raise RuntimeError("dataset registry differs from its lock")
    current_method_hashes = {
        relative: sha256(ROOT / relative)
        for relative in method_lock["locked_file_hashes"]
    }
    if current_method_hashes != method_lock["locked_file_hashes"]:
        raise RuntimeError("method package differs from its lock")
    current_execution_hashes = {
        relative: sha256(ROOT / relative)
        for relative in execution_lock["locked_file_hashes"]
    }
    if current_execution_hashes != execution_lock["locked_file_hashes"]:
        raise RuntimeError("execution pipeline differs from its lock")
    STAGING.mkdir(parents=True, exist_ok=False)
    dataset_dir = STAGING / "datasets"
    feature_dir = STAGING / "feature_partitions"
    dataset_dir.mkdir()
    feature_dir.mkdir()
    schedules: list[dict[str, object]] = []
    capacities: list[dict[str, object]] = []
    artifacts: list[Path] = []
    try:
        for candidate_id, entry in sorted(config["datasets"].items()):
            source_receipt_path = (
                ROOT / "artifacts" / "source_download_v1" / "datasets" / f"{candidate_id}.json"
            )
            source_receipt = read_json(source_receipt_path)
            audit, current_schedule, current_capacity, features = audit_one(
                candidate_id, entry, source_receipt, config
            )
            audit_path = dataset_dir / f"{candidate_id}.json"
            audit_path.write_text(
                json.dumps(audit, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            artifacts.append(audit_path)
            feature_path = feature_dir / f"{candidate_id}.tsv.gz"
            with gzip.open(feature_path, "wt", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(features[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(features)
            artifacts.append(feature_path)
            schedules.extend(current_schedule)
            capacities.extend(current_capacity)
        schedule_path = STAGING / "donor_schedule.tsv"
        capacity_path = STAGING / "role_capacity.tsv"
        write_tsv(schedule_path, schedules)
        write_tsv(capacity_path, capacities)
        artifacts.extend([schedule_path, capacity_path])
        receipt = {
            "schema_version": "2.0",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "decision": "PASS_ALL_SOURCE_SCHEMAS_AND_DONOR_CAPACITY",
            "public_method_name": "scRIVE",
            "dataset_count": len(config["datasets"]),
            "execution_unit_count": sum(
                int(value["outer_folds"]) for value in config["datasets"].values()
            ),
            "h5ad_opened": True,
            "author_label_values_accessed": False,
            "expression_values_accessed": False,
            "query_outcomes_accessed": False,
            "dataset_registry_sha256": sha256(CONFIG),
            "donor_block_assignment_policy_sha256": sha256(DONOR_POLICY),
            "dataset_protocol_lock_sha256": sha256(DATASET_LOCK),
            "method_benchmark_lock_sha256": sha256(METHOD_LOCK),
            "execution_contract_lock_sha256": sha256(EXECUTION_LOCK),
            "source_download_receipt_sha256": sha256(DOWNLOAD),
            "schema_audit_script_sha256": sha256(Path(__file__).resolve()),
            "metadata_io_script_sha256": sha256(ROOT / "scripts" / "h5ad_metadata_io_v1.py"),
            "artifact_hashes": {
                path.relative_to(STAGING).as_posix(): sha256(path)
                for path in sorted(artifacts)
            },
        }
        (STAGING / "receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        STAGING.replace(FINAL)
        print(json.dumps(receipt, indent=2, sort_keys=True))
    except BaseException as error:
        failure = {
            "schema_version": "1.0",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "decision": "TECHNICAL_OR_SCHEMA_FAILURE_BEFORE_PASS",
            "error_type": type(error).__name__,
            "error": str(error),
            "author_label_values_accessed": False,
            "expression_values_accessed": False,
            "query_outcomes_accessed": False,
        }
        (STAGING / "failure_receipt.json").write_text(
            json.dumps(failure, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
