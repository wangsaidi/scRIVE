"""Run the locked singleton scRIVE queue on all firewalled C19 folds."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import importlib.util
import json
import shutil
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P39_ROOT = ROOT.parent / "p39_fresh_external_confirmation_v1"
P41_ROOT = ROOT.parent / "p41_donor_robust_submodular_queue_v1"
P42_ROOT = ROOT.parent / "p42_uniform_donor_robust_queue_v1"
for candidate in (
    P42_ROOT / "src",
    P41_ROOT / "src",
    P39_ROOT,
    P39_ROOT / "src",
):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from pipeline import selector_execution_v3 as state_builder  # noqa: E402
from pipeline.scrive_execution_v1 import canonical_sha256  # noqa: E402
from scrive.comparators import (  # noqa: E402
    ComparatorPlan,
    build_ordering_comparator_plan,
)
from scrive.firewall import assert_safe_selector_payload  # noqa: E402
from scrive.partition import ReviewAction, ReviewGroup  # noqa: E402
from scrive_open.ontology import CellOntology  # noqa: E402
from scrive_p42.method import build_scrive_order  # noqa: E402


def _load_p39_runner() -> object:
    path = P39_ROOT / "scripts" / "run_label_free_selector_v1.py"
    spec = importlib.util.spec_from_file_location("p39_selector_runner_v1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the frozen P39 selector helpers")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_p39_runner()

SELECTOR_ROOT = ROOT / "data" / "firewalled_v3"
PLAN_FINAL = ROOT / "data" / "selector_plans_v1"
PLAN_STAGE = ROOT / "data" / ".selector_plans_v1.staging"
ARTIFACT_FINAL = ROOT / "artifacts" / "label_free_selector_execution_v1"
ARTIFACT_STAGE = ROOT / "artifacts" / ".label_free_selector_execution_v1.staging"
FIREWALL_AUDIT = ROOT / "artifacts" / "firewall_audit_v1" / "receipt.json"
EXECUTION_LOCK = ROOT / "locks" / "execution_pipeline_lock_v1.json"
METHOD_CONFIG = ROOT / "config" / "upstream_evidence_registry_v1.json"
EXECUTION_CONFIG = ROOT / "config" / "execution_registry_v1.json"
SELECTOR_CONFIG = ROOT / "config" / "selector_execution_registry_v1.json"
REFERENCE_POLICY = ROOT / "config" / "reference_label_resolution_v3.json"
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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def verify_prerequisites() -> dict[str, Any]:
    outputs = (PLAN_FINAL, PLAN_STAGE, ARTIFACT_FINAL, ARTIFACT_STAGE)
    if any(path.exists() for path in outputs):
        raise SystemExit("selector output or staging path already exists")
    lock = verify_lock()
    if not lock.get("authorizes_label_free_selector_after_firewall_audit"):
        raise RuntimeError("execution lock does not authorize selector execution")
    firewall = read_json(FIREWALL_AUDIT)
    if firewall.get("decision") != (
        "PASS_C19_FIREWALL_AUDIT_SELECTOR_EXECUTION_AUTHORIZED"
    ):
        raise RuntimeError("independent firewall audit did not pass")
    if firewall.get("query_label_values_accessed"):
        raise RuntimeError("firewall audit reports query-label access")
    config = read_json(SELECTOR_CONFIG)
    units = sorted(path.name for path in SELECTOR_ROOT.iterdir() if path.is_dir())
    if units != sorted(map(str, config["execution_units"])):
        raise RuntimeError("materialized units differ from the frozen registry")
    return config


def singleton_plan(
    template: ComparatorPlan,
    comparator_id: str,
    ordered_group_ids: Sequence[str],
    *,
    seed: int | None = None,
) -> ComparatorPlan:
    by_group = {action.group_ids[0]: action for action in template.actions}
    ids = tuple(map(str, ordered_group_ids))
    if len(ids) != len(by_group) or set(ids) != set(by_group):
        raise RuntimeError(f"{comparator_id} does not cover every group exactly once")
    actions = tuple(
        replace(by_group[group_id], action_rank=rank)
        for rank, group_id in enumerate(ids, start=1)
    )
    action_hash = canonical_sha256([asdict(action) for action in actions])
    return replace(
        template,
        comparator_id=comparator_id,
        actions=actions,
        action_plan_sha256=action_hash,
        seed=seed,
        status="PASS_SINGLETON_ORDERING",
    )


def build_scRIVE_plan(
    groups: Sequence[ReviewGroup],
    facility: ComparatorPlan,
) -> tuple[ComparatorPlan, dict[str, object], dict[str, object]]:
    canonical = tuple(sorted(groups, key=lambda group: group.group_id))
    probabilities = np.square(
        np.asarray([group.representation for group in canonical], dtype=np.float64)
    )
    sizes = np.asarray([group.group_size for group in canonical], dtype=np.float64)
    ids = tuple(group.group_id for group in canonical)
    donors = tuple(group.donor_id for group in canonical)
    plan = build_scrive_order(probabilities, sizes, ids, donors)
    reversed_plan = build_scrive_order(
        probabilities[::-1],
        sizes[::-1],
        tuple(reversed(ids)),
        tuple(reversed(donors)),
    )
    ordered_ids = tuple(ids[index] for index in plan.order_indices)
    reversed_ids = tuple(
        tuple(reversed(ids))[index] for index in reversed_plan.order_indices
    )
    replay = {
        "sequence_identical": ordered_ids == reversed_ids,
        "sequence_sha256_identical": (
            plan.certificate.sequence_sha256
            == reversed_plan.certificate.sequence_sha256
        ),
        "canonical_input_sha256_identical": (
            plan.certificate.input_sha256 == reversed_plan.certificate.input_sha256
        ),
        "sealed_values_opened": False,
    }
    certificate = asdict(plan.certificate)
    if not (
        all(replay[key] for key in replay if key != "sealed_values_opened")
        and certificate["all_groups_emitted_once"]
        and certificate["objective_monotone"]
        and certificate["greedy_marginals_nonincreasing"]
    ):
        raise RuntimeError("scRIVE singleton certificate or reverse replay failed")
    return singleton_plan(facility, "scRIVE", ordered_ids), certificate, replay


def build_comparator_plans(
    groups: Sequence[ReviewGroup],
    eligible: Sequence[str],
    config: dict[str, Any],
) -> tuple[
    ComparatorPlan,
    dict[str, object],
    dict[str, object],
    list[tuple[str, str, ComparatorPlan]],
]:
    canonical = tuple(sorted(groups, key=lambda group: group.group_id))
    facility = build_ordering_comparator_plan(
        "FacilityLocation", canonical, eligible
    )
    scrive, certificate, replay = build_scRIVE_plan(canonical, facility)
    plans: list[tuple[str, str, ComparatorPlan]] = [
        ("scRIVE", "proposed", scrive),
        ("FacilityLocation", "primary_comparator", facility),
    ]
    for comparator_id in ("DirectFine", "EntropyQueue", "CoreSetKCenter"):
        plan = build_ordering_comparator_plan(comparator_id, canonical, eligible)
        plans.append((comparator_id, "secondary_comparator", plan))
    largest_ids = tuple(
        group.group_id
        for group in sorted(
            canonical, key=lambda group: (-group.group_size, group.group_id)
        )
    )
    plans.append(
        (
            "GreedyLargest",
            "secondary_comparator",
            singleton_plan(facility, "GreedyLargest", largest_ids),
        )
    )
    random_config = config["random_comparator"]
    seeds = tuple(
        range(
            int(random_config["seed_first"]),
            int(random_config["seed_last"]) + 1,
        )
    )
    if len(seeds) != int(random_config["seed_count"]):
        raise RuntimeError("frozen RandomSingleton seed range is inconsistent")
    canonical_ids = np.asarray(
        [group.group_id for group in canonical], dtype=object
    )
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ordered_ids = tuple(map(str, canonical_ids[rng.permutation(len(canonical_ids))]))
        plan_id = f"RandomSingleton__seed_{seed}"
        plans.append(
            (
                plan_id,
                "random_comparator",
                singleton_plan(facility, plan_id, ordered_ids, seed=seed),
            )
        )
    return scrive, certificate, replay, plans


def configure_state_gate() -> None:
    gate = read_json(REFERENCE_POLICY)["absolute_applicability_gate"]
    state_builder.MINIMUM_RESOLVABLE_REFERENCE_CELLS = int(
        gate["minimum_resolvable_reference_cells"]
    )
    state_builder.MINIMUM_RESOLVABLE_REFERENCE_CLASSES = int(
        gate["minimum_resolvable_reference_classes"]
    )
    state_builder.MINIMUM_RESOLVABLE_REFERENCE_DONORS = int(
        gate["minimum_resolvable_reference_donors"]
    )


def execute_unit(
    unit_id: str,
    output_root: Path,
    ontology: CellOntology,
    selector_config: dict[str, Any],
) -> dict[str, object]:
    started = time.perf_counter()
    source_root = SELECTOR_ROOT / unit_id
    manifest = base.verify_selector_manifest(source_root)
    metadata = base.read_tsv_gz(source_root / "cell_metadata.tsv.gz")
    features = base.read_tsv_gz(source_root / "feature_metadata.tsv.gz")
    reference = base.read_tsv_gz(source_root / "reference_labels.tsv.gz")
    counts = base.load_csr(source_root)
    if counts.shape != (len(metadata), len(features)):
        raise RuntimeError("selector counts and metadata shapes differ")
    reference_by_cell = {
        row["cell_id"]: row["reference_node_id"] for row in reference
    }
    reference_by_analysis_row = {
        int(row["analysis_row"]): reference_by_cell[row["cell_id"]]
        for row in metadata
        if row["role"] == "reference" and row["cell_id"] in reference_by_cell
    }
    execution = read_json(EXECUTION_CONFIG)
    method = read_json(METHOD_CONFIG)
    unit_root = output_root / unit_id
    unit_root.mkdir(parents=True, exist_ok=False)
    stage_times: dict[str, float] = {}
    with base.PeakRSSMonitor() as monitor:
        stage = time.perf_counter()
        state = state_builder.build_outcome_blind_selector_state_v3(
            counts,
            [row["feature_id"] for row in features],
            [row["role"] for row in metadata],
            [row["donor_id"] for row in metadata],
            reference_by_analysis_row,
            ontology,
            representation_config=execution["representation"],
            method_config=method,
            execution_config=execution,
        )
        stage_times["outcome_blind_state"] = time.perf_counter() - stage
        del counts
        base.write_state_artifacts(unit_root, state, metadata, features)

        stage = time.perf_counter()
        _, certificate, replay, plans = build_comparator_plans(
            state.review_inputs.groups,
            sorted(state.review_inputs.eligible_group_ids),
            selector_config,
        )
        stage_times["all_singleton_queues"] = time.perf_counter() - stage
        certificate_path = unit_root / "scRIVE_certificate.json"
        replay_path = unit_root / "scRIVE_reverse_replay.json"
        write_json(certificate_path, certificate)
        write_json(replay_path, replay)
        plan_summaries = [
            base.save_plan(unit_root, plan_id, family, plan)
            for plan_id, family, plan in plans
        ]
    expected_count = 1 + len(selector_config["deterministic_comparators"]) + int(
        selector_config["random_comparator"]["seed_count"]
    )
    if len(plan_summaries) != expected_count:
        raise RuntimeError("plan inventory differs from the frozen registry")
    unit_manifest = {
        "schema_version": "1.0",
        "public_method_name": "scRIVE",
        "unit_id": unit_id,
        "status": "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT",
        "source_selector_manifest_sha256": sha256(
            source_root / "selector_manifest.json"
        ),
        "group_count": len(state.review_inputs.groups),
        "eligible_group_count": len(state.review_inputs.eligible_group_ids),
        "forced_group_count": len(state.review_inputs.groups)
        - len(state.review_inputs.eligible_group_ids),
        "plan_count": len(plan_summaries),
        "plans": plan_summaries,
        "scRIVE_certificate_relative_path": certificate_path.relative_to(
            unit_root
        ).as_posix(),
        "scRIVE_certificate_sha256": sha256(certificate_path),
        "scRIVE_reverse_replay_relative_path": replay_path.relative_to(
            unit_root
        ).as_posix(),
        "scRIVE_reverse_replay_sha256": sha256(replay_path),
        "stage_runtime_seconds": stage_times,
        "total_runtime_seconds": time.perf_counter() - started,
        "peak_resident_memory_gib": monitor.peak_gib,
        "sealed_values_opened": False,
        "files": base.tree_hashes(unit_root, exclude={"unit_manifest.json"}),
    }
    assert_safe_selector_payload(unit_manifest)
    write_json(unit_root / "unit_manifest.json", unit_manifest)
    return {
        "unit_id": unit_id,
        "status": unit_manifest["status"],
        "group_count": unit_manifest["group_count"],
        "plan_count": unit_manifest["plan_count"],
        "runtime_seconds": unit_manifest["total_runtime_seconds"],
        "peak_resident_memory_gib": unit_manifest[
            "peak_resident_memory_gib"
        ],
        "unit_manifest_sha256": sha256(unit_root / "unit_manifest.json"),
    }


def main() -> None:
    selector_config = verify_prerequisites()
    configure_state_gate()
    PLAN_STAGE.mkdir(parents=True, exist_ok=False)
    ARTIFACT_STAGE.mkdir(parents=True, exist_ok=False)
    ontology = CellOntology.from_obographs_json(ONTOLOGY_PATH)
    results: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for unit_id in selector_config["execution_units"]:
        if failures:
            results.append(
                {
                    "unit_id": unit_id,
                    "status": "NOT_RUN_AFTER_PRIOR_STRUCTURAL_STOP",
                    "sealed_values_opened": False,
                }
            )
            continue
        try:
            results.append(
                execute_unit(str(unit_id), PLAN_STAGE, ontology, selector_config)
            )
        except BaseException as error:
            failure = {
                "unit_id": str(unit_id),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            failure_root = PLAN_STAGE / str(unit_id)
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
            results.append({**failure, "status": "UNIT_STRUCTURAL_STOP"})
    passed = not failures and all(
        row["status"] == "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT"
        for row in results
    )
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "PASS_ALL_C19_LABEL_FREE_PLANS_READY_FOR_STRUCTURAL_AUDIT"
            if passed
            else "STOP_C19_LABEL_FREE_STRUCTURAL_FAILURE_OUTCOMES_REMAIN_SEALED"
        ),
        "public_method_name": "scRIVE",
        "unit_count": len(results),
        "passed_unit_count": sum(
            row["status"] == "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT"
            for row in results
        ),
        "failure_count": len(failures),
        "failures": failures,
        "units": results,
        "execution_pipeline_lock_sha256": sha256(EXECUTION_LOCK),
        "firewall_audit_sha256": sha256(FIREWALL_AUDIT),
        "P42_method_lock_sha256": sha256(
            P42_ROOT / "locks" / "scrive_method_lock_v1.json"
        ),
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
