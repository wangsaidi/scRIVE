"""Run every frozen label-free scRIVE plan without opening private outcomes."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
import gzip
import hashlib
import io
import json
import shutil
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from math import ceil, nextafter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import psutil
from scipy import sparse

from pipeline.selector_execution_v1 import (
    action_rows,
    build_exact_k_variant,
    build_greedy_no_exact_variant,
    build_outcome_blind_selector_state,
    build_review_state_from_semantic_groups,
    compact_plan_metadata,
    exact_plan_as_variant,
)
from pipeline.scrive_execution_v1 import canonical_sha256
from scrive.comparators import (
    PAIRING_COMPARATORS,
    build_ordering_comparator_plan,
    build_pairing_comparator_plan,
)
from scrive.firewall import assert_safe_selector_payload
from scrive.partition import build_region_pool
from scrive.quotient import (
    build_action_efficient_review_plan,
    canonicalize_groups,
    quotient_sequence,
)
from scrive_open.ontology import CellOntology


ROOT = Path(__file__).resolve().parents[1]
SELECTOR_ROOT = ROOT / "data" / "firewalled_v1"
PLAN_FINAL = ROOT / "data" / "selector_plans_v1"
PLAN_STAGE = ROOT / "data" / ".selector_plans_v1.staging"
ARTIFACT_FINAL = ROOT / "artifacts" / "label_free_selector_execution_v1"
ARTIFACT_STAGE = ROOT / "artifacts" / "label_free_selector_execution_v1.staging"
FIREWALL_AUDIT = ROOT / "artifacts" / "firewall_audit_v1" / "receipt.json"
SELECTOR_LOCK = ROOT / "artifacts" / "selector_execution_code_lock_v1" / "receipt.json"
METHOD_CONFIG = ROOT / "config" / "method_registry_v1.json"
EXECUTION_CONFIG = ROOT / "config" / "execution_registry_v1.json"
SELECTOR_CONFIG = ROOT / "config" / "selector_execution_registry_v1.json"
ONTOLOGY_PATH = (
    ROOT.parent
    / "p1_dataset_protocol_v1"
    / "ontology"
    / "cell_ontology_basic_v2026-06-08.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fraction_for_exact_target(target: int, group_count: int) -> float:
    """Encode an integer matched budget through the comparator fraction API."""

    if group_count <= 0 or target < 0 or target > group_count // 2:
        raise ValueError("invalid exact comparator target")
    if target == 0:
        return 0.0
    fraction = target / group_count
    for _ in range(16):
        observed = ceil(fraction * group_count)
        if observed == target:
            return fraction
        fraction = nextafter(
            fraction,
            0.0 if observed > target else float("inf"),
        )
    raise RuntimeError("could not encode the certified comparator target")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_tsv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv_gz(
    path: Path, rows: Iterable[Mapping[str, object]], fields: list[str]
) -> int:
    count = 0
    memory = io.BytesIO()
    with gzip.GzipFile(fileobj=memory, mode="wb", mtime=0, filename="") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
                count += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(memory.getvalue())
    return count


def save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)


def load_csr(root: Path, prefix: str = "counts") -> sparse.csr_matrix:
    shape = read_json(root / f"{prefix}_shape.json")["shape"]
    matrix = sparse.csr_matrix(
        (
            np.load(root / f"{prefix}_data.npy", allow_pickle=False),
            np.load(root / f"{prefix}_indices.npy", allow_pickle=False),
            np.load(root / f"{prefix}_indptr.npy", allow_pickle=False),
        ),
        shape=tuple(map(int, shape)),
    )
    if not matrix.has_sorted_indices:
        raise RuntimeError("selector CSR indices are not sorted")
    return matrix


def tree_hashes(root: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    excluded = exclude or set()
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in excluded
    }


class PeakRSSMonitor:
    def __init__(self) -> None:
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._peak = 0
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.05):
            self._peak = max(self._peak, int(self._process.memory_info().rss))

    def __enter__(self) -> "PeakRSSMonitor":
        self._peak = int(self._process.memory_info().rss)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._peak = max(self._peak, int(self._process.memory_info().rss))
        self._stop.set()
        self._thread.join()

    @property
    def peak_gib(self) -> float:
        return self._peak / (1024**3)


def verify_prerequisites() -> dict[str, Any]:
    if PLAN_FINAL.exists() or PLAN_STAGE.exists() or ARTIFACT_FINAL.exists() or ARTIFACT_STAGE.exists():
        raise SystemExit("selector execution output or staging directory exists")
    firewall = read_json(FIREWALL_AUDIT)
    if firewall.get("decision") != "PASS_FIREWALL_AUDIT_SELECTOR_EXECUTION_AUTHORIZED":
        raise RuntimeError("independent firewall audit has not authorized selector execution")
    if firewall.get("query_label_values_accessed"):
        raise RuntimeError("firewall audit reports query-label access")
    lock = read_json(SELECTOR_LOCK)
    if lock.get("decision") != "SELECTOR_EXECUTION_CODE_FROZEN_BEFORE_EXPRESSION_ACCESS":
        raise RuntimeError("selector execution code lock is absent or changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"selector-locked file changed: {relative}")
    selector_config = read_json(SELECTOR_CONFIG)
    actual_units = sorted(path.name for path in SELECTOR_ROOT.iterdir() if path.is_dir())
    if actual_units != sorted(selector_config["execution_units"]):
        raise RuntimeError("materialized selector units differ from the frozen registry")
    return selector_config


def verify_selector_manifest(unit_root: Path) -> dict[str, Any]:
    manifest = read_json(unit_root / "selector_manifest.json")
    for relative, expected in manifest["files"].items():
        path = unit_root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"selector materialization hash mismatch: {path}")
    return manifest


def save_plan(
    unit_root: Path,
    plan_id: str,
    family: str,
    plan: object,
) -> dict[str, object]:
    safe_id = plan_id.replace("/", "_").replace("\\", "_")
    actions = tuple(getattr(plan, "actions"))
    rows = action_rows(actions)
    if not rows:
        raise RuntimeError(f"plan has no actions: {plan_id}")
    action_path = unit_root / "plans" / f"{safe_id}.actions.tsv.gz"
    write_tsv_gz(action_path, rows, list(rows[0]))
    metadata = compact_plan_metadata(plan)
    metadata.update(
        {
            "plan_id": plan_id,
            "family": family,
            "selected_region_ids": [
                pair.region_id for pair in getattr(plan, "selected_pairs", ())
            ],
            "phases": [
                asdict(phase) for phase in getattr(plan, "phases", ())
            ],
            "actions_relative_path": action_path.relative_to(unit_root).as_posix(),
            "actions_file_sha256": sha256(action_path),
        }
    )
    assert_safe_selector_payload(metadata)
    metadata_path = unit_root / "plans" / f"{safe_id}.metadata.json"
    write_json(metadata_path, metadata)
    return {
        "plan_id": plan_id,
        "family": family,
        "status": str(metadata.get("status", "PASS")),
        "metadata_relative_path": metadata_path.relative_to(unit_root).as_posix(),
        "metadata_sha256": sha256(metadata_path),
        "actions_relative_path": action_path.relative_to(unit_root).as_posix(),
        "actions_sha256": sha256(action_path),
    }


def write_candidate_pool(
    unit_root: Path, candidates: Sequence[object], expected_hash: str
) -> dict[str, object]:
    rows = []
    for candidate in candidates:
        payload = asdict(candidate)
        payload["group_ids"] = json.dumps(payload["group_ids"], ensure_ascii=True)
        payload["donor_ids"] = json.dumps(payload["donor_ids"], ensure_ascii=True)
        rows.append(payload)
    path = unit_root / "scrive_candidate_pool.tsv.gz"
    fields = list(rows[0]) if rows else ["region_id"]
    write_tsv_gz(path, rows, fields)
    observed = hashlib.sha256(
        json.dumps(
            [asdict(candidate) for candidate in candidates],
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if observed != expected_hash:
        raise RuntimeError("saved candidate pool differs from the scRIVE plan")
    return {
        "candidate_count": len(candidates),
        "candidate_pool_sha256": observed,
        "candidate_file_sha256": sha256(path),
    }


def write_state_artifacts(
    unit_root: Path,
    state: object,
    metadata: list[dict[str, str]],
    feature_rows: list[dict[str, str]],
) -> None:
    query_metadata = [row for row in metadata if row["role"] == "query"]
    if len(query_metadata) != len(state.query_analysis_indices):
        raise RuntimeError("query metadata and selector state differ")
    membership: list[dict[str, object]] = []
    group_by_query_row: dict[int, str] = {}
    for group in state.semantic_plan.groups:
        for query_row in group.cell_indices:
            if int(query_row) in group_by_query_row:
                raise RuntimeError("query row appears in multiple semantic groups")
            group_by_query_row[int(query_row)] = group.group_id
    for query_row, row in enumerate(query_metadata):
        membership.append(
            {
                "query_row": query_row,
                "analysis_row": int(row["analysis_row"]),
                "cell_id": row["cell_id"],
                "donor_id": row["donor_id"],
                "map_ontology_node": state.query_map_nodes[query_row],
                "unknown_probability": float(state.query_unknown_probability[query_row]),
                "group_id": group_by_query_row[query_row],
            }
        )
    write_tsv_gz(
        unit_root / "query_group_membership.tsv.gz",
        membership,
        list(membership[0]),
    )

    review_by_id = {group.group_id: group for group in state.review_inputs.groups}
    evidence_by_id = {
        item.candidate_id: (index, item)
        for index, item in enumerate(state.group_evidence.evidence)
    }
    group_rows: list[dict[str, object]] = []
    for semantic in state.semantic_plan.groups:
        index, evidence = evidence_by_id[semantic.group_id]
        review = review_by_id[semantic.group_id]
        group_rows.append(
            {
                "group_id": semantic.group_id,
                "donor_id": semantic.donor_id,
                "semantic_node": semantic.semantic_node,
                "group_size": semantic.size,
                "construction": semantic.construction,
                "medoid_query_row": semantic.medoid_index,
                "dispersion": semantic.dispersion,
                "aggregate_map_node": state.review_inputs.original_map_node_by_group[
                    semantic.group_id
                ],
                "credible_anchor": review.ontology_anchor,
                "anchor_mass": evidence.anchor_mass,
                "unknown_probability": evidence.unknown_probability,
                "raw_reference_distance": float(
                    state.group_evidence.raw_reference_distance[index]
                ),
                "cross_donor_distance": float(
                    state.group_evidence.cross_donor_distance[index]
                ),
                "recurrence": float(state.group_evidence.recurrence[index]),
                "rare_lineage_score": evidence.rare_lineage_score,
                "quality_score": review.quality_score,
                "review_priority": review.review_priority,
                "eligible_for_pairing": int(
                    semantic.group_id in state.review_inputs.eligible_group_ids
                ),
                "ontology_lift": state.review_inputs.ontology_lift_by_group.get(
                    semantic.group_id, -1
                ),
                "forced_reasons": json.dumps(
                    state.review_inputs.forced_reasons_by_group[semantic.group_id],
                    ensure_ascii=True,
                ),
            }
        )
    write_tsv_gz(
        unit_root / "group_evidence.tsv.gz", group_rows, list(group_rows[0])
    )
    write_tsv_gz(
        unit_root / "selected_features.tsv.gz",
        (
            {
                "rank": rank,
                "selector_feature_index": int(selector_index),
                "feature_id": feature_rows[int(selector_index)]["feature_id"],
                "population_variance": float(variance),
            }
            for rank, (selector_index, variance) in enumerate(
                zip(
                    state.representation.selected_indices,
                    state.representation.selected_variance,
                    strict=True,
                ),
                start=1,
            )
        ),
        ["rank", "selector_feature_index", "feature_id", "population_variance"],
    )
    save_array(
        unit_root / "query_latent.npy",
        state.representation.latent[state.query_analysis_indices],
    )
    save_array(unit_root / "query_posterior.npy", state.query_posterior)
    save_array(
        unit_root / "query_unknown_probability.npy",
        state.query_unknown_probability,
    )
    save_array(unit_root / "representation_components.npy", state.representation.components)
    save_array(
        unit_root / "representation_explained_variance_ratio.npy",
        state.representation.explained_variance_ratio,
    )
    save_array(
        unit_root / "group_latent_centroids.npy",
        np.asarray([group.centroid for group in state.semantic_plan.groups], dtype=np.float32),
    )
    save_array(
        unit_root / "group_sqrt_probabilities.npy",
        np.asarray(
            [group.representation for group in state.review_inputs.groups],
            dtype=np.float32,
        ),
    )
    write_json(
        unit_root / "state_metadata.json",
        {
            "class_names": list(state.reference_model.class_names),
            "class_nodes": list(state.reference_model.class_nodes),
            "semantic_group_plan_sha256": state.semantic_plan.plan_sha256,
            "semantic_group_count": len(state.semantic_plan.groups),
            "subminimum_strata_count": len(state.semantic_plan.subminimum_strata),
            "subminimum_cells": state.semantic_plan.subminimum_cells,
            "eligible_group_count": len(state.review_inputs.eligible_group_ids),
            "forced_group_count": len(state.review_inputs.groups)
            - len(state.review_inputs.eligible_group_ids),
            "probability_boundary_repair": dict(
                state.probability_boundary_repair
            ),
            "sealed_values_opened": False,
        },
    )


def execute_unit(
    unit_id: str,
    output_root: Path,
    ontology: CellOntology,
    selector_config: dict[str, Any],
) -> dict[str, object]:
    started = time.perf_counter()
    source_root = SELECTOR_ROOT / unit_id
    manifest = verify_selector_manifest(source_root)
    metadata = read_tsv_gz(source_root / "cell_metadata.tsv.gz")
    feature_rows = read_tsv_gz(source_root / "feature_metadata.tsv.gz")
    reference_rows = read_tsv_gz(source_root / "reference_labels.tsv.gz")
    counts = load_csr(source_root)
    if counts.shape != (len(metadata), len(feature_rows)):
        raise RuntimeError("selector counts and metadata shapes differ")
    reference_by_cell = {
        row["cell_id"]: row["reference_node_id"] for row in reference_rows
    }
    reference_by_analysis_row = {
        int(row["analysis_row"]): reference_by_cell[row["cell_id"]]
        for row in metadata
        if row["role"] == "reference"
    }
    method_config = read_json(METHOD_CONFIG)
    execution_config = read_json(EXECUTION_CONFIG)
    unit_root = output_root / unit_id
    unit_root.mkdir(parents=True, exist_ok=False)
    stage_times: dict[str, float] = {}
    with PeakRSSMonitor() as monitor:
        stage_started = time.perf_counter()
        state = build_outcome_blind_selector_state(
            counts,
            [row["feature_id"] for row in feature_rows],
            [row["role"] for row in metadata],
            [row["donor_id"] for row in metadata],
            reference_by_analysis_row,
            ontology,
            representation_config=execution_config["representation"],
            method_config=method_config,
            execution_config=execution_config,
        )
        stage_times["state_construction"] = time.perf_counter() - stage_started
        del counts
        write_state_artifacts(unit_root, state, metadata, feature_rows)

        method = method_config
        ordered_groups = canonicalize_groups(state.review_inputs.groups)
        exact_kwargs = {
            "action_reduction_fraction": float(
                method["exact_budget"]["action_reduction_fraction"]
            ),
            "minimum_affinity": float(
                method["pair_candidates"]["minimum_hellinger_affinity"]
            ),
            "beam_width": int(method["pair_candidates"]["beam_width"]),
            "quality_integer_scale": int(method["integer_scales"]["quality"]),
            "affinity_integer_scale": int(method["integer_scales"]["affinity"]),
            "time_limit_seconds_per_phase": float(
                method["solver"]["time_limit_seconds_per_phase"]
            ),
        }
        stage_started = time.perf_counter()
        scrive_final = build_action_efficient_review_plan(
            ordered_groups,
            state.review_inputs.eligible_group_ids,
            state.review_inputs.ontology_lift_by_group,
            **exact_kwargs,
        )
        reversed_final = build_action_efficient_review_plan(
            tuple(reversed(ordered_groups)),
            state.review_inputs.eligible_group_ids,
            state.review_inputs.ontology_lift_by_group,
            **exact_kwargs,
        )
        scrive_plan = replace(
            scrive_final.matching_plan,
            actions=scrive_final.actions,
            action_plan_sha256=scrive_final.action_plan_sha256,
        )
        reversed_plan = replace(
            reversed_final.matching_plan,
            actions=reversed_final.actions,
            action_plan_sha256=reversed_final.action_plan_sha256,
        )
        invariance = {
            "candidate_pool": scrive_plan.candidate_pool_sha256
            == reversed_plan.candidate_pool_sha256,
            "selected_pairs": scrive_plan.selected_pairs_sha256
            == reversed_plan.selected_pairs_sha256,
            "action_plan": scrive_plan.action_plan_sha256
            == reversed_plan.action_plan_sha256,
            "facility_base_order": (
                scrive_final.prefix_certificate.base_order_sha256
                == reversed_final.prefix_certificate.base_order_sha256
            ),
            "quotient_order": (
                scrive_final.prefix_certificate.quotient_order_sha256
                == reversed_final.prefix_certificate.quotient_order_sha256
            ),
        }
        if not all(invariance.values()):
            raise RuntimeError("scRIVE reverse-input replay changed a frozen hash")
        stage_times["scrive_and_reverse_replay"] = time.perf_counter() - stage_started
        matched_fraction = fraction_for_exact_target(
            scrive_plan.certified_pair_count,
            len(ordered_groups),
        )
        comparator_beam_width = scrive_plan.final_beam_width

        write_json(
            unit_root / "scRIVE_prefix_certificate.json",
            asdict(scrive_final.prefix_certificate),
        )
        plan_summaries = [save_plan(unit_root, "scRIVE", "proposed", scrive_plan)]
        candidates = build_region_pool(
            (
                group
                for group in ordered_groups
                if group.group_id in state.review_inputs.eligible_group_ids
            ),
            packet_sizes=(2,),
            minimum_affinity=exact_kwargs["minimum_affinity"],
            beam_width=comparator_beam_width,
        )
        candidate_summary = write_candidate_pool(
            unit_root, candidates, scrive_plan.candidate_pool_sha256
        )

        comparator_failures: list[dict[str, str]] = []
        stage_started = time.perf_counter()
        deterministic_pairing = sorted(PAIRING_COMPARATORS.difference({"RandomPair"}))
        for comparator_id in deterministic_pairing:
            try:
                plan = build_pairing_comparator_plan(
                    comparator_id,
                    ordered_groups,
                    state.review_inputs.eligible_group_ids,
                    state.review_inputs.ontology_lift_by_group,
                    action_reduction_fraction=matched_fraction,
                    minimum_affinity=exact_kwargs["minimum_affinity"],
                    beam_width=comparator_beam_width,
                    time_limit_seconds_per_phase=exact_kwargs[
                        "time_limit_seconds_per_phase"
                    ],
                )
                plan_summaries.append(
                    save_plan(unit_root, comparator_id, "comparator", plan)
                )
            except BaseException as error:
                comparator_failures.append(
                    {
                        "plan_id": comparator_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
        for comparator_id in selector_config["plan_families"][
            "deterministic_comparators"
        ]:
            if comparator_id in deterministic_pairing:
                continue
            try:
                plan = build_ordering_comparator_plan(
                    comparator_id,
                    ordered_groups,
                    state.review_inputs.eligible_group_ids,
                )
                plan_summaries.append(
                    save_plan(unit_root, comparator_id, "comparator", plan)
                )
            except BaseException as error:
                comparator_failures.append(
                    {
                        "plan_id": comparator_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
        random_spec = selector_config["plan_families"]["random_comparator"][
            "seeds"
        ]
        random_seeds = range(int(random_spec["first"]), int(random_spec["last"]) + 1)
        if len(random_seeds) != int(random_spec["count"]):
            raise RuntimeError("random seed registry is internally inconsistent")
        for seed in random_seeds:
            try:
                plan = build_pairing_comparator_plan(
                    "RandomPair",
                    ordered_groups,
                    state.review_inputs.eligible_group_ids,
                    state.review_inputs.ontology_lift_by_group,
                    seed=seed,
                    action_reduction_fraction=matched_fraction,
                    minimum_affinity=exact_kwargs["minimum_affinity"],
                    beam_width=comparator_beam_width,
                    time_limit_seconds_per_phase=exact_kwargs[
                        "time_limit_seconds_per_phase"
                    ],
                )
                plan_summaries.append(
                    save_plan(
                        unit_root,
                        f"RandomPair__seed_{seed}",
                        "random_comparator",
                        plan,
                    )
                )
            except BaseException as error:
                comparator_failures.append(
                    {
                        "plan_id": f"RandomPair__seed_{seed}",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
        stage_times["comparators"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        ablation_failures: list[dict[str, str]] = []
        variant_kwargs = {
            "action_reduction_fraction": matched_fraction,
            "minimum_affinity": exact_kwargs["minimum_affinity"],
            "beam_width": comparator_beam_width,
            "time_limit_seconds_per_phase": exact_kwargs[
                "time_limit_seconds_per_phase"
            ],
        }
        variants = (
            ("scRIVE_no_ontology_lift", {"zero_lift": True}),
            ("scRIVE_no_donor_uniqueness", {"allow_same_donor": True}),
            ("scRIVE_no_quality_objective", {"zero_quality": True}),
            ("scRIVE_no_affinity_objective", {"zero_affinity": True}),
        )
        for plan_id, flags in variants:
            try:
                plan = build_exact_k_variant(
                    plan_id,
                    ordered_groups,
                    state.review_inputs.eligible_group_ids,
                    state.review_inputs.ontology_lift_by_group,
                    **variant_kwargs,
                    **flags,
                )
                ordered_actions, _ = quotient_sequence(
                    plan.actions, scrive_final.facility_plan.actions
                )
                plan = replace(
                    plan,
                    actions=ordered_actions,
                    action_plan_sha256=canonical_sha256(
                        [asdict(action) for action in ordered_actions]
                    ),
                )
                plan_summaries.append(save_plan(unit_root, plan_id, "ablation", plan))
            except BaseException as error:
                ablation_failures.append(
                    {
                        "plan_id": plan_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
        try:
            evidence_config = execution_config["group_evidence"]
            eligibility = execution_config["region_eligibility"]
            alternate_evidence, alternate_review, alternate_repair = (
                build_review_state_from_semantic_groups(
                    state.semantic_plan,
                    state.reference_model,
                    ontology,
                    credible_mass=float(evidence_config["credible_anchor_mass"]),
                    recurrence_knn=int(
                        evidence_config["cross_donor_recurrence_knn"]
                    ),
                    unknown_weights=selector_config[
                        "no_conformal_unknown_weights"
                    ],
                    novelty_anchor_backoff_threshold=float(
                        evidence_config["novelty_anchor_backoff_threshold"]
                    ),
                    novelty_anchor_backoff_levels=int(
                        evidence_config["novelty_anchor_backoff_levels"]
                    ),
                    epsilon=float(evidence_config["epsilon"]),
                    minimum_group_size=int(eligibility["minimum_group_size"]),
                    minimum_anchor_mass=float(
                        eligibility["minimum_credible_anchor_mass"]
                    ),
                    maximum_unknown_probability=float(
                        eligibility["maximum_unknown_probability"]
                    ),
                )
            )
            alternate_final = build_action_efficient_review_plan(
                canonicalize_groups(alternate_review.groups),
                alternate_review.eligible_group_ids,
                alternate_review.ontology_lift_by_group,
                **{
                    **exact_kwargs,
                    "action_reduction_fraction": matched_fraction,
                    "beam_width": comparator_beam_width,
                },
            )
            alternate = replace(
                alternate_final.matching_plan,
                actions=alternate_final.actions,
                action_plan_sha256=alternate_final.action_plan_sha256,
            )
            alternate_variant = exact_plan_as_variant(
                "scRIVE_no_conformal_component", alternate
            )
            plan_summaries.append(
                save_plan(
                    unit_root,
                    "scRIVE_no_conformal_component",
                    "ablation",
                    alternate_variant,
                )
            )
            write_json(
                unit_root / "no_conformal_component_metadata.json",
                {
                    "eligible_group_count": len(alternate_review.eligible_group_ids),
                    "forced_group_count": len(alternate_review.groups)
                    - len(alternate_review.eligible_group_ids),
                    "probability_boundary_repair": alternate_repair,
                    "group_unknown_probability": [
                        float(item.unknown_probability)
                        for item in alternate_evidence.evidence
                    ],
                },
            )
        except BaseException as error:
            ablation_failures.append(
                {
                    "plan_id": "scRIVE_no_conformal_component",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        try:
            no_exact = build_greedy_no_exact_variant(
                ordered_groups,
                state.review_inputs.eligible_group_ids,
                state.review_inputs.ontology_lift_by_group,
                action_reduction_fraction=matched_fraction,
                minimum_affinity=exact_kwargs["minimum_affinity"],
                beam_width=comparator_beam_width,
            )
            no_exact_actions, _ = quotient_sequence(
                no_exact.actions, scrive_final.facility_plan.actions
            )
            no_exact = replace(
                no_exact,
                actions=no_exact_actions,
                action_plan_sha256=canonical_sha256(
                    [asdict(action) for action in no_exact_actions]
                ),
            )
            plan_summaries.append(
                save_plan(
                    unit_root,
                    "scRIVE_no_exact_optimization",
                    "ablation",
                    no_exact,
                )
            )
        except BaseException as error:
            ablation_failures.append(
                {
                    "plan_id": "scRIVE_no_exact_optimization",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        stage_times["ablations"] = time.perf_counter() - stage_started

    deterministic_expected = len(
        selector_config["plan_families"]["deterministic_comparators"]
    )
    random_expected = int(
        selector_config["plan_families"]["random_comparator"]["seeds"]["count"]
    )
    comparator_count = sum(
        item["family"] in {"comparator", "random_comparator"}
        for item in plan_summaries
    )
    if comparator_failures or comparator_count != deterministic_expected + random_expected:
        raise RuntimeError(
            "one or more frozen comparator plans failed: "
            + json.dumps(comparator_failures, ensure_ascii=True, sort_keys=True)
        )
    unit_manifest = {
        "schema_version": "1.0",
        "unit_id": unit_id,
        "status": "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT",
        "source_selector_manifest_sha256": sha256(
            source_root / "selector_manifest.json"
        ),
        "source_cell_count": int(manifest["cell_count"]),
        "source_feature_count": int(manifest["feature_count"]),
        "group_count": len(state.review_inputs.groups),
        "eligible_group_count": len(state.review_inputs.eligible_group_ids),
        "scrive_exact_k": scrive_plan.target_pair_count,
        "scrive_requested_pair_count": scrive_plan.requested_pair_count,
        "scrive_certified_k_star": scrive_plan.certified_pair_count,
        "scrive_maximum_pair_capacity": scrive_plan.maximum_pair_capacity,
        "scrive_applicability_status": scrive_plan.applicability_status,
        "scrive_target_attainment_fraction": scrive_plan.target_attainment_fraction,
        "scrive_final_beam_width": scrive_plan.final_beam_width,
        "scrive_complete_safe_graph_enumerated": (
            scrive_plan.complete_safe_graph_enumerated
        ),
        "scrive_action_count": scrive_plan.total_action_count,
        "scrive_action_reduction_fraction": scrive_plan.action_reduction_fraction,
        "prefix_coverage_certificate": asdict(scrive_final.prefix_certificate),
        "prefix_coverage_certificate_sha256": sha256(
            unit_root / "scRIVE_prefix_certificate.json"
        ),
        "reverse_input_invariance": invariance,
        "candidate_summary": candidate_summary,
        "plan_count": len(plan_summaries),
        "comparator_count": comparator_count,
        "ablation_count": sum(
            item["family"] == "ablation" for item in plan_summaries
        ),
        "ablation_failures": ablation_failures,
        "plans": plan_summaries,
        "stage_runtime_seconds": stage_times,
        "total_runtime_seconds": time.perf_counter() - started,
        "peak_resident_memory_gib": monitor.peak_gib,
        "private_directory_opened": False,
        "sealed_values_opened": False,
    }
    assert_safe_selector_payload(unit_manifest)
    unit_manifest["files"] = tree_hashes(
        unit_root, exclude={"unit_manifest.json"}
    )
    write_json(unit_root / "unit_manifest.json", unit_manifest)
    return {
        "unit_id": unit_id,
        "status": unit_manifest["status"],
        "group_count": unit_manifest["group_count"],
        "eligible_group_count": unit_manifest["eligible_group_count"],
        "scrive_exact_k": unit_manifest["scrive_exact_k"],
        "scrive_action_count": unit_manifest["scrive_action_count"],
        "plan_count": unit_manifest["plan_count"],
        "ablation_failure_count": len(ablation_failures),
        "runtime_seconds": unit_manifest["total_runtime_seconds"],
        "peak_resident_memory_gib": unit_manifest["peak_resident_memory_gib"],
        "unit_manifest_sha256": sha256(unit_root / "unit_manifest.json"),
    }


def main() -> None:
    selector_config = verify_prerequisites()
    PLAN_STAGE.mkdir(parents=True, exist_ok=False)
    ARTIFACT_STAGE.mkdir(parents=True, exist_ok=False)
    ontology = CellOntology.from_obographs_json(ONTOLOGY_PATH)
    unit_results: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    stop_after_failure = bool(
        selector_config["failure_policy"]["stop_after_first_unit_failure"]
    )
    for unit_id in selector_config["execution_units"]:
        if failures and stop_after_failure:
            unit_results.append(
                {
                    "unit_id": unit_id,
                    "status": "NOT_RUN_AFTER_PRIOR_STRUCTURAL_STOP",
                    "sealed_values_opened": False,
                }
            )
            continue
        try:
            unit_results.append(
                execute_unit(unit_id, PLAN_STAGE, ontology, selector_config)
            )
        except BaseException as error:
            failure = {
                "unit_id": unit_id,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            failure_root = PLAN_STAGE / unit_id
            failure_root.mkdir(parents=True, exist_ok=True)
            write_json(
                failure_root / "unit_failure.json",
                {
                    **failure,
                    "status": "UNIT_STRUCTURAL_STOP",
                    "sealed_values_opened": False,
                    "sealed_value_release_authorized": False,
                },
            )
            unit_results.append(
                {
                    "unit_id": unit_id,
                    "status": "UNIT_STRUCTURAL_STOP",
                    "failure_sha256": sha256(
                        failure_root / "unit_failure.json"
                    ),
                }
            )
    passed = not failures and len(unit_results) == len(selector_config["execution_units"])
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "PASS_ALL_LABEL_FREE_PLANS_READY_FOR_STRUCTURAL_AUDIT"
            if passed
            else "STOP_LABEL_FREE_STRUCTURAL_FAILURE_OUTCOMES_REMAIN_SEALED"
        ),
        "public_method_name": "scRIVE",
        "unit_count": len(unit_results),
        "passed_unit_count": sum(
            result["status"] == "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT"
            for result in unit_results
        ),
        "failure_count": len(failures),
        "not_run_after_stop_count": sum(
            result["status"] == "NOT_RUN_AFTER_PRIOR_STRUCTURAL_STOP"
            for result in unit_results
        ),
        "failures": failures,
        "units": unit_results,
        "selector_code_lock_sha256": sha256(SELECTOR_LOCK),
        "firewall_audit_sha256": sha256(FIREWALL_AUDIT),
        "ontology_sha256": sha256(ONTOLOGY_PATH),
        "plan_root": PLAN_FINAL.relative_to(ROOT).as_posix(),
        "sealed_values_opened": False,
        "sealed_value_release_authorized": False,
        "structural_audit_required": passed,
    }
    assert_safe_selector_payload(receipt)
    write_json(ARTIFACT_STAGE / "receipt.json", receipt)
    PLAN_STAGE.replace(PLAN_FINAL)
    ARTIFACT_STAGE.replace(ARTIFACT_FINAL)
    print(
        json.dumps(
            {
                "decision": receipt["decision"],
                "passed_unit_count": receipt["passed_unit_count"],
                "failure_count": receipt["failure_count"],
                "sealed_values_opened": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
