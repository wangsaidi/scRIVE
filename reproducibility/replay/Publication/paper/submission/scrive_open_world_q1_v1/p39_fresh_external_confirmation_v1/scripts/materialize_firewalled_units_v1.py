"""Materialize role-isolated selector and sealed private confirmatory stores."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "scripts"), str(ROOT / "src")]

from h5ad_metadata_io_v1 import (  # noqa: E402
    dataframe_index_key,
    decode_scalar,
    nonmissing_strings,
    read_encoded_array,
)
from h5ad_sparse_io_v1 import (  # noqa: E402
    audit_and_library_sizes,
    extract_rows_all_features,
)
from scrive_execution_v1 import (  # noqa: E402
    balanced_capacity_apportionment,
    select_cells_by_hash,
)
from scrive_open.ontology import CellOntology, normalize_cl_id  # noqa: E402


CONFIG = ROOT / "config" / "dataset_registry_v1.json"
EXECUTION_CONFIG = ROOT / "config" / "execution_registry_v1.json"
DOWNLOAD = ROOT / "artifacts" / "source_download_v1" / "receipt.json"
SCHEMA = ROOT / "artifacts" / "source_schema_audit_v1" / "receipt.json"
SCHEMA_ROOT = ROOT / "artifacts" / "source_schema_audit_v1"
EXECUTION_LOCK = ROOT / "artifacts" / "execution_contract_lock_v1" / "receipt.json"
ONTOLOGY = (
    ROOT.parent
    / "p1_dataset_protocol_v1"
    / "ontology"
    / "cell_ontology_basic_v2026-06-08.json"
)
SELECTOR_FINAL = ROOT / "data" / "firewalled_v1"
PRIVATE_FINAL = ROOT / "data" / "private_outcomes_v1"
ARTIFACT_FINAL = ROOT / "artifacts" / "firewalled_materialization_v1"
SELECTOR_STAGE = ROOT / "data" / ".firewalled_v1.staging"
PRIVATE_STAGE = ROOT / "data" / ".private_outcomes_v1.staging"
ARTIFACT_STAGE = ROOT / "artifacts" / "firewalled_materialization_v1.staging"
MISSING = "__SCRIVE_MISSING__"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(32 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def write_tsv_gz(path: Path, rows: Iterable[dict[str, object]], fields: list[str]) -> int:
    count = 0
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, fieldnames=fields, delimiter="\t")
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
                    count += 1
    return count


def optional_strings(values: np.ndarray) -> tuple[str, ...]:
    output: list[str] = []
    for value in values:
        if value is None:
            output.append(MISSING)
            continue
        text = decode_scalar(value).strip()
        output.append(text if text and text.casefold() not in {"nan", "none"} else MISSING)
    return tuple(output)


def save_csr(root: Path, prefix: str, matrix: sparse.spmatrix) -> dict[str, object]:
    value = sparse.csr_matrix(matrix, dtype=np.float32, copy=False)
    value.sum_duplicates()
    value.sort_indices()
    files = {
        "data": root / f"{prefix}_data.npy",
        "indices": root / f"{prefix}_indices.npy",
        "indptr": root / f"{prefix}_indptr.npy",
        "shape": root / f"{prefix}_shape.json",
    }
    np.save(files["data"], value.data, allow_pickle=False)
    np.save(files["indices"], value.indices.astype(np.int64), allow_pickle=False)
    np.save(files["indptr"], value.indptr.astype(np.int64), allow_pickle=False)
    write_json(
        files["shape"],
        {
            "format": "csr_matrix",
            "shape": [int(value.shape[0]), int(value.shape[1])],
            "stored_values": int(value.nnz),
            "dtype": str(value.dtype),
        },
    )
    return {
        "shape": [int(value.shape[0]), int(value.shape[1])],
        "stored_values": int(value.nnz),
        "files": {name: path.name for name, path in files.items()},
    }


def tree_hashes(root: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    omitted = exclude or set()
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in omitted
    }


def verify_execution_lock(lock: dict[str, Any]) -> None:
    if lock.get("decision") != "SCRIVE_EXECUTION_CONTRACT_FROZEN_BEFORE_EXPRESSION_ACCESS":
        raise RuntimeError("execution contract is not frozen")
    if not lock.get("authorizes_expression_materialization_after_source_schema_pass"):
        raise RuntimeError("execution contract does not authorize materialization")
    for relative, expected in lock["locked_file_hashes"].items():
        path = (ROOT.parent / relative) if relative.startswith("p1_") else (ROOT / relative)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"execution-locked file changed: {relative}")
    inherited = lock["inherited_method_file_hashes"]
    for relative, expected in inherited.items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"method-locked file changed: {relative}")


def load_schedule() -> list[dict[str, str]]:
    with (SCHEMA_ROOT / "donor_schedule.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_feature_partition(candidate_id: str) -> list[dict[str, str]]:
    path = SCHEMA_ROOT / "feature_partitions" / f"{candidate_id}.tsv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def role_donors(
    schedule: list[dict[str, str]], candidate_id: str, outer_fold: int
) -> dict[str, tuple[str, ...]]:
    rows = [
        row
        for row in schedule
        if row["candidate_id"] == candidate_id
        and int(row["outer_fold"]) == outer_fold
    ]
    output = {
        role: tuple(sorted(row["donor_id"] for row in rows if row["role"] == role))
        for role in ("reference", "calibration", "query")
    }
    if any(not values for values in output.values()):
        raise RuntimeError(f"role donor schedule is incomplete: {candidate_id}/F{outer_fold}")
    if sum(map(len, output.values())) != len(set().union(*map(set, output.values()))):
        raise RuntimeError("donor appears in more than one role")
    return output


def source_receipt(candidate_id: str) -> dict[str, Any]:
    return read_json(
        ROOT / "artifacts" / "source_download_v1" / "datasets" / f"{candidate_id}.json"
    )


def materialize_unit(
    *,
    candidate_id: str,
    outer_fold: int,
    entry: dict[str, Any],
    execution: dict[str, Any],
    source: Path,
    cell_ids: tuple[str, ...],
    donor_ids: tuple[str, ...],
    author_label_key: str,
    author_labels: tuple[str, ...],
    canonical_labels: tuple[str, ...],
    canonical_nodes: tuple[str, ...],
    feature_ids: tuple[str, ...],
    feature_partition: list[dict[str, str]],
    library_sizes: np.ndarray,
    raw_node: h5py.Group | h5py.Dataset,
    schedule: list[dict[str, str]],
    ontology: CellOntology,
) -> dict[str, object]:
    unit_id = candidate_id if int(entry["outer_folds"]) == 1 else f"{candidate_id}_F{outer_fold}"
    selector_root = SELECTOR_STAGE / unit_id
    private_root = PRIVATE_STAGE / unit_id
    selector_root.mkdir(parents=True, exist_ok=False)
    private_root.mkdir(parents=True, exist_ok=False)
    donors_by_role = role_donors(schedule, candidate_id, outer_fold)
    positive = library_sizes > 0
    cells_per_role = int(execution["cohort_materialization"]["cells_per_role"])
    donor_seed = str(read_json(CONFIG)["cohort"]["cell_selection_seed"])
    selected_by_role: dict[str, np.ndarray] = {}
    allocation_rows: list[dict[str, object]] = []
    donors_array = np.asarray(donor_ids, dtype=str)
    cells_array = np.asarray(cell_ids, dtype=str)
    for role in execution["cohort_materialization"]["role_order"]:
        capacities = {
            donor: int(np.sum(positive & (donors_array == donor)))
            for donor in donors_by_role[role]
        }
        allocation = balanced_capacity_apportionment(
            capacities,
            cells_per_role,
            seed=donor_seed,
            scope=f"{candidate_id}|{outer_fold}|{role}",
        )
        role_mask = positive & np.isin(donors_array, donors_by_role[role])
        available_rows = np.flatnonzero(role_mask)
        local = select_cells_by_hash(
            cells_array[available_rows],
            donors_array[available_rows],
            allocation,
            seed=donor_seed,
            dataset_id=candidate_id,
            outer_fold=outer_fold,
            role=role,
        )
        selected_by_role[role] = available_rows[local]
        for donor in sorted(capacities):
            allocation_rows.append(
                {
                    "unit_id": unit_id,
                    "role": role,
                    "donor_id": donor,
                    "positive_library_cells": capacities[donor],
                    "selected_cells": allocation[donor],
                }
            )
    ordered_rows = np.concatenate(
        [selected_by_role[role] for role in execution["cohort_materialization"]["role_order"]]
    )
    if len(set(map(int, ordered_rows))) != 3 * cells_per_role:
        raise RuntimeError("selected role cells overlap or have an incorrect count")
    full_counts = extract_rows_all_features(raw_node, ordered_rows)
    if np.any(np.asarray(full_counts.sum(axis=1)).ravel() <= 0):
        raise RuntimeError("a selected cell has a non-positive extracted library")
    partition_by_index = {int(row["feature_index"]): row for row in feature_partition}
    if set(partition_by_index) != set(range(len(feature_ids))):
        raise RuntimeError("feature partition does not cover raw features exactly")
    selector_columns = np.asarray(
        sorted(index for index, row in partition_by_index.items() if row["partition"] == "selector"),
        dtype=np.int64,
    )
    heldout_columns = np.asarray(
        sorted(index for index, row in partition_by_index.items() if row["partition"] == "heldout"),
        dtype=np.int64,
    )
    if len(selector_columns) + len(heldout_columns) != len(feature_ids):
        raise RuntimeError("feature partition contains an unknown category")
    selector_counts = full_counts[:, selector_columns].tocsr()
    query_start = 2 * cells_per_role
    heldout_query_counts = full_counts[query_start:, heldout_columns].tocsr()
    del full_counts

    metadata_rows: list[dict[str, object]] = []
    reference_rows: list[dict[str, object]] = []
    offset = 0
    for role in execution["cohort_materialization"]["role_order"]:
        for source_row in selected_by_role[role]:
            source_index = int(source_row)
            metadata_rows.append(
                {
                    "analysis_row": offset,
                    "source_row": source_index,
                    "cell_id": cell_ids[source_index],
                    "donor_id": donor_ids[source_index],
                    "role": role,
                }
            )
            if role == "reference":
                node = normalize_cl_id(canonical_nodes[source_index])
                if node not in ontology.nodes:
                    raise RuntimeError(
                        f"selected reference ontology node is unresolved in {unit_id}"
                    )
                reference_rows.append(
                    {"cell_id": cell_ids[source_index], "reference_node_id": node}
                )
            offset += 1
    write_tsv_gz(
        selector_root / "cell_metadata.tsv.gz",
        metadata_rows,
        ["analysis_row", "source_row", "cell_id", "donor_id", "role"],
    )
    write_tsv_gz(
        selector_root / "reference_labels.tsv.gz",
        reference_rows,
        ["cell_id", "reference_node_id"],
    )
    selector_feature_rows = [
        {
            "selector_feature_index": local,
            "source_feature_index": int(source_index),
            "feature_id": feature_ids[int(source_index)],
            "partition": "selector",
        }
        for local, source_index in enumerate(selector_columns)
    ]
    write_tsv_gz(
        selector_root / "feature_metadata.tsv.gz",
        selector_feature_rows,
        ["selector_feature_index", "source_feature_index", "feature_id", "partition"],
    )
    selector_matrix = save_csr(selector_root, "counts", selector_counts)

    query_selected = selected_by_role["query"]
    query_selected_order = {int(row): index for index, row in enumerate(query_selected)}
    query_population = np.flatnonzero(
        positive & np.isin(donors_array, donors_by_role["query"])
    )
    private_outcome_rows = (
        {
            "source_row": int(source_row),
            "cell_id": cell_ids[int(source_row)],
            "donor_id": donor_ids[int(source_row)],
            "author_label": author_labels[int(source_row)],
            "canonical_label": canonical_labels[int(source_row)],
            "canonical_ontology_term_id": canonical_nodes[int(source_row)],
            "selected_for_evaluation": int(int(source_row) in query_selected_order),
            "evaluation_query_row": query_selected_order.get(int(source_row), -1),
        }
        for source_row in query_population
    )
    private_outcome_count = write_tsv_gz(
        private_root / "query_population_outcomes.tsv.gz",
        private_outcome_rows,
        [
            "source_row",
            "cell_id",
            "donor_id",
            "author_label",
            "canonical_label",
            "canonical_ontology_term_id",
            "selected_for_evaluation",
            "evaluation_query_row",
        ],
    )
    heldout_feature_rows = [
        {
            "heldout_feature_index": local,
            "source_feature_index": int(source_index),
            "feature_id": feature_ids[int(source_index)],
            "partition": "heldout",
        }
        for local, source_index in enumerate(heldout_columns)
    ]
    write_tsv_gz(
        private_root / "heldout_feature_metadata.tsv.gz",
        heldout_feature_rows,
        ["heldout_feature_index", "source_feature_index", "feature_id", "partition"],
    )
    heldout_matrix = save_csr(private_root, "heldout_query_counts", heldout_query_counts)

    selector_manifest_path = selector_root / "selector_manifest.json"
    selector_manifest = {
        "schema_version": "1.0",
        "public_method_name": "scRIVE",
        "unit_id": unit_id,
        "candidate_id": candidate_id,
        "outer_fold": outer_fold,
        "cell_count": len(metadata_rows),
        "reference_cell_count": len(reference_rows),
        "feature_count": len(selector_columns),
        "matrix": selector_matrix,
        "files": tree_hashes(selector_root),
    }
    write_json(selector_manifest_path, selector_manifest)
    private_manifest_path = private_root / "private_manifest.json"
    private_manifest = {
        "schema_version": "1.0",
        "unit_id": unit_id,
        "candidate_id": candidate_id,
        "outer_fold": outer_fold,
        "query_population_cells": private_outcome_count,
        "selected_query_cells": len(query_selected),
        "author_label_key": author_label_key,
        "canonical_label_key": str(entry["canonical_label_key"]),
        "canonical_ontology_key": str(entry["canonical_ontology_key"]),
        "heldout_feature_count": len(heldout_columns),
        "heldout_matrix": heldout_matrix,
        "files": tree_hashes(private_root),
        "release_status": "sealed_until_structural_go",
    }
    write_json(private_manifest_path, private_manifest)
    return {
        "unit_id": unit_id,
        "candidate_id": candidate_id,
        "outer_fold": outer_fold,
        "source_relative_path": source.relative_to(ROOT).as_posix(),
        "selected_cells": len(metadata_rows),
        "cells_per_role": cells_per_role,
        "query_population_cells": private_outcome_count,
        "author_label_key": author_label_key,
        "selector_features": len(selector_columns),
        "heldout_features": len(heldout_columns),
        "selector_manifest_sha256": sha256(selector_manifest_path),
        "private_manifest_sha256": sha256(private_manifest_path),
        "allocation_rows": allocation_rows,
        "selector_values_include_query_labels": False,
        "private_outcome_values_materialized": True,
        "private_outcome_values_analyzed": False,
    }


def main() -> None:
    outputs = [
        SELECTOR_FINAL,
        PRIVATE_FINAL,
        ARTIFACT_FINAL,
        SELECTOR_STAGE,
        PRIVATE_STAGE,
        ARTIFACT_STAGE,
    ]
    if any(path.exists() for path in outputs):
        raise SystemExit("materialization output or staging directory exists")
    config = read_json(CONFIG)
    execution = read_json(EXECUTION_CONFIG)
    download = read_json(DOWNLOAD)
    schema = read_json(SCHEMA)
    execution_lock = read_json(EXECUTION_LOCK)
    if download.get("decision") != "PASS_ALL_LOCKED_SOURCES_DOWNLOADED_HASHED_CONTENTS_UNOPENED":
        raise RuntimeError("source download did not pass")
    if schema.get("decision") != "PASS_ALL_SOURCE_SCHEMAS_AND_DONOR_CAPACITY":
        raise RuntimeError("source schema and donor capacity audit did not pass")
    verify_execution_lock(execution_lock)
    SELECTOR_STAGE.mkdir(parents=True, exist_ok=False)
    PRIVATE_STAGE.mkdir(parents=True, exist_ok=False)
    ARTIFACT_STAGE.mkdir(parents=True, exist_ok=False)
    (ARTIFACT_STAGE / "datasets").mkdir()
    schedule = load_schedule()
    ontology = CellOntology.from_obographs_json(ONTOLOGY)
    units: list[dict[str, object]] = []
    allocation_rows: list[dict[str, object]] = []
    try:
        for candidate_id, entry in sorted(config["datasets"].items()):
            receipt = source_receipt(candidate_id)
            source = ROOT / receipt["relative_path"]
            if source.stat().st_size != int(entry["expected_bytes"]):
                raise RuntimeError(f"source byte count changed: {candidate_id}")
            if sha256(source) != receipt["sha256"]:
                raise RuntimeError(f"source hash changed: {candidate_id}")
            feature_partition = load_feature_partition(candidate_id)
            with h5py.File(source, "r") as handle:
                obs = handle["obs"]
                raw_var = handle["raw"]["var"]
                obs_index = dataframe_index_key(obs)
                var_index = dataframe_index_key(raw_var)
                donor_key = read_json(
                    SCHEMA_ROOT / "datasets" / f"{candidate_id}.json"
                )["donor_key"]
                author_key = read_json(
                    SCHEMA_ROOT / "datasets" / f"{candidate_id}.json"
                )["author_label_key_present"]
                cell_ids = nonmissing_strings(read_encoded_array(obs, obs_index), "cell_id")
                donor_ids = nonmissing_strings(read_encoded_array(obs, donor_key), "donor_id")
                feature_ids = nonmissing_strings(
                    read_encoded_array(raw_var, var_index), "feature_id"
                )
                author_labels = optional_strings(read_encoded_array(obs, author_key))
                canonical_labels = optional_strings(
                    read_encoded_array(obs, entry["canonical_label_key"])
                )
                canonical_nodes = optional_strings(
                    read_encoded_array(obs, entry["canonical_ontology_key"])
                )
                raw_node = handle["raw"]["X"]
                library_sizes, count_audit = audit_and_library_sizes(raw_node)
                if len(cell_ids) != len(library_sizes):
                    raise RuntimeError(f"raw rows and cell IDs differ: {candidate_id}")
                count_audit_path = ARTIFACT_STAGE / "datasets" / f"{candidate_id}.json"
                write_json(
                    count_audit_path,
                    {
                        "candidate_id": candidate_id,
                        "source_sha256": receipt["sha256"],
                        "raw_count_audit": asdict(count_audit),
                        "label_values_reported": False,
                    },
                )
                for outer_fold in range(1, int(entry["outer_folds"]) + 1):
                    unit = materialize_unit(
                        candidate_id=candidate_id,
                        outer_fold=outer_fold,
                        entry=entry,
                        execution=execution,
                        source=source,
                        cell_ids=cell_ids,
                        donor_ids=donor_ids,
                        author_label_key=author_key,
                        author_labels=author_labels,
                        canonical_labels=canonical_labels,
                        canonical_nodes=canonical_nodes,
                        feature_ids=feature_ids,
                        feature_partition=feature_partition,
                        library_sizes=library_sizes,
                        raw_node=raw_node,
                        schedule=schedule,
                        ontology=ontology,
                    )
                    allocation_rows.extend(unit.pop("allocation_rows"))
                    units.append(unit)
        write_tsv_gz(
            ARTIFACT_STAGE / "role_allocation.tsv.gz",
            allocation_rows,
            [
                "unit_id",
                "role",
                "donor_id",
                "positive_library_cells",
                "selected_cells",
            ],
        )
        write_tsv_gz(
            ARTIFACT_STAGE / "unit_summary.tsv.gz",
            units,
            list(units[0]),
        )
        receipt = {
            "schema_version": "1.0",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "decision": "FIREWALLED_MATERIALIZATION_COMPLETE_AUDIT_REQUIRED",
            "public_method_name": "scRIVE",
            "unit_count": len(units),
            "dataset_count": len(config["datasets"]),
            "selector_root": SELECTOR_FINAL.relative_to(ROOT).as_posix(),
            "private_root": PRIVATE_FINAL.relative_to(ROOT).as_posix(),
            "source_download_receipt_sha256": sha256(DOWNLOAD),
            "source_schema_receipt_sha256": sha256(SCHEMA),
            "execution_contract_lock_sha256": sha256(EXECUTION_LOCK),
            "materializer_sha256": sha256(Path(__file__).resolve()),
            "sparse_io_sha256": sha256(ROOT / "scripts" / "h5ad_sparse_io_v1.py"),
            "selector_values_include_query_labels": False,
            "selector_values_include_heldout_expression": False,
            "private_outcome_values_materialized": True,
            "private_outcome_values_analyzed": False,
            "query_outcome_release_authorized": False,
            "selector_execution_authorized": False,
            "units": units,
        }
        write_json(ARTIFACT_STAGE / "receipt.json", receipt)
        SELECTOR_STAGE.replace(SELECTOR_FINAL)
        PRIVATE_STAGE.replace(PRIVATE_FINAL)
        ARTIFACT_STAGE.replace(ARTIFACT_FINAL)
        print(
            json.dumps(
                {
                    "decision": receipt["decision"],
                    "unit_count": len(units),
                    "private_outcome_values_reported": False,
                },
                sort_keys=True,
            )
        )
    except BaseException as error:
        write_json(
            ARTIFACT_STAGE / "failure_receipt.json",
            {
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "decision": "MATERIALIZATION_FAILURE_RETAINED",
                "error_type": type(error).__name__,
                "error": str(error),
                "private_outcome_values_reported": False,
                "selector_execution_authorized": False,
            },
        )
        raise


if __name__ == "__main__":
    main()
