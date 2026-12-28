"""Release and evaluate C19 outcomes only after the label-free structural GO."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P39_ROOT = ROOT.parent / "p39_fresh_external_confirmation_v1"
for candidate in (P39_ROOT, P39_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from pipeline.outcome_evaluation_v1 import (  # noqa: E402
    QueueBootstrapResult,
    build_group_outcomes,
    donor_bootstrap_weights,
    queue_bootstrap_auc,
    summarize_contrast,
)
from scrive.evaluation import (  # noqa: E402
    LabelEligibility,
    QueueOutcomeMetrics,
    classify_query_labels,
    evaluate_action_queue,
)
from scrive.partition import ReviewAction  # noqa: E402


PRIVATE_ROOT = ROOT / "data" / "private_outcomes_v3"
PLAN_ROOT = ROOT / "data" / "selector_plans_v1"
STRUCTURAL_GO = (
    ROOT / "artifacts" / "label_free_structural_audit_v1" / "receipt.json"
)
EXECUTION_LOCK = ROOT / "locks" / "execution_pipeline_lock_v1.json"
CONFIG_PATH = ROOT / "config" / "outcome_evaluation_registry_v1.json"
OUTPUT = ROOT / "artifacts" / "sealed_outcome_evaluation_v1"
STAGE = ROOT / "artifacts" / ".sealed_outcome_evaluation_v1.staging"


@dataclass(frozen=True)
class UnitResult:
    unit_id: str
    eligibility: LabelEligibility
    point: Mapping[str, QueueOutcomeMetrics | None]
    bootstrap: Mapping[str, QueueBootstrapResult]
    random_point: Mapping[str, QueueOutcomeMetrics]
    random_bootstrap: Mapping[str, QueueBootstrapResult]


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


def read_tsv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv_gz(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    fields: Sequence[str],
) -> None:
    memory = io.BytesIO()
    with gzip.GzipFile(fileobj=memory, mode="wb", mtime=0, filename="") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=list(fields), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(memory.getvalue())


def parse_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"invalid serialized boolean: {value}")


def optional_float(value: str) -> float | None:
    return None if value == "" else float(value)


def read_actions(path: Path) -> tuple[ReviewAction, ...]:
    return tuple(
        ReviewAction(
            action_rank=int(row["action_rank"]),
            action_id=row["action_id"],
            action_type=row["action_type"],
            group_ids=tuple(json.loads(row["group_ids"])),
            donor_ids=tuple(json.loads(row["donor_ids"])),
            ontology_anchor=row["ontology_anchor"],
            proposed_node=row["proposed_node"],
            group_count=int(row["group_count"]),
            cell_count=int(row["cell_count"]),
            minimum_affinity=optional_float(row["minimum_affinity"]),
            mean_affinity=optional_float(row["mean_affinity"]),
            mean_quality=float(row["mean_quality"]),
            mean_stability=float(row["mean_stability"]),
            review_priority=float(row["review_priority"]),
            forced_individual=parse_bool(row["forced_individual"]),
        )
        for row in read_tsv_gz(path)
    )


def verify_lock_and_release() -> dict[str, Any]:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("sealed outcome output exists; refusing to overwrite")
    lock = read_json(EXECUTION_LOCK)
    if lock.get("decision") != (
        "P43_EXECUTION_PIPELINE_FROZEN_BEFORE_EXPRESSION_OR_LABEL_VALUE_ACCESS"
    ):
        raise RuntimeError("P43 execution pipeline lock changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = (ROOT / str(relative)).resolve()
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"execution-locked file changed: {relative}")
    structural = read_json(STRUCTURAL_GO)
    if structural.get("decision") != (
        "GO_C19_LABEL_FREE_STRUCTURE_SEALED_OUTCOME_RELEASE_AUTHORIZED"
    ):
        raise RuntimeError("label-free structural GO is absent")
    if not structural.get("sealed_value_release_authorized"):
        raise RuntimeError("structural audit did not authorize release")
    return structural


def eligibility_for(
    population: Sequence[Mapping[str, str]], config: dict[str, Any]
) -> LabelEligibility:
    thresholds = config["rare_state_thresholds"]
    return classify_query_labels(
        [str(row[config["label_source"]]) for row in population],
        [str(row["donor_id"]) for row in population],
        technical_labels=config["technical_label_policy"]["excluded_exact_values"],
        primary_minimum_prevalence=float(
            thresholds["primary_minimum_prevalence"]
        ),
        primary_maximum_prevalence=float(
            thresholds["primary_maximum_prevalence"]
        ),
        primary_minimum_cells=int(thresholds["primary_minimum_cells"]),
        primary_minimum_donors=int(thresholds["primary_minimum_donors"]),
        primary_minimum_recurrent_donors=int(
            thresholds["primary_minimum_recurrent_donors"]
        ),
        minimum_cells_per_recurrent_donor=int(
            thresholds["primary_minimum_cells_per_recurrent_donor"]
        ),
        secondary_minimum_prevalence=float(
            thresholds["secondary_minimum_prevalence"]
        ),
        secondary_maximum_prevalence=float(
            thresholds["secondary_maximum_prevalence"]
        ),
        secondary_minimum_cells=int(thresholds["secondary_minimum_cells"]),
    )


def verify_private_manifest(root: Path) -> dict[str, Any]:
    manifest = read_json(root / "private_manifest.json")
    for relative, expected in manifest["files"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"sealed private file changed: {path}")
    return manifest


def load_plan_actions(unit_id: str) -> dict[str, tuple[ReviewAction, ...]]:
    root = PLAN_ROOT / unit_id
    manifest = read_json(root / "unit_manifest.json")
    actions: dict[str, tuple[ReviewAction, ...]] = {}
    for summary in manifest["plans"]:
        plan_id = str(summary["plan_id"])
        path = root / str(summary["actions_relative_path"])
        if sha256(path) != summary["actions_sha256"]:
            raise RuntimeError(f"frozen action file changed: {unit_id}/{plan_id}")
        actions[plan_id] = read_actions(path)
    return actions


def evaluate_unit(
    unit_id: str,
    config: dict[str, Any],
    output_rows: dict[str, list[dict[str, object]]],
) -> UnitResult:
    private_root = PRIVATE_ROOT / unit_id
    plan_root = PLAN_ROOT / unit_id
    verify_private_manifest(private_root)
    population = read_tsv_gz(private_root / "query_population_outcomes.tsv.gz")
    selected = [row for row in population if row["selected_for_evaluation"] == "1"]
    if len(selected) != 8000:
        raise RuntimeError(f"selected query count changed: {unit_id}")
    label_field = str(config["label_source"])
    eligibility = eligibility_for(population, config)
    membership = read_tsv_gz(plan_root / "query_group_membership.tsv.gz")
    outcomes = build_group_outcomes(membership, selected, label_field=label_field)
    group_rows = read_tsv_gz(plan_root / "group_evidence.tsv.gz")
    group_to_donor = {row["group_id"]: row["donor_id"] for row in group_rows}
    actions = load_plan_actions(unit_id)
    directfine_count = len(actions["DirectFine"])
    budgets = tuple(map(float, config["action_budgets"]))
    replicates = int(config["bootstrap"]["replicates"])
    fold_index = int(unit_id.rsplit("F", 1)[1])
    donors, weights = donor_bootstrap_weights(
        [row["donor_id"] for row in population],
        replicates=replicates,
        seed=int(config["bootstrap"]["seed"]) + fold_index,
    )
    primary_ids = [
        "scRIVE",
        "FacilityLocation",
        *map(str, config["secondary_comparators"][:-1]),
    ]
    point: dict[str, QueueOutcomeMetrics | None] = {}
    bootstrap: dict[str, QueueBootstrapResult] = {}
    random_point: dict[str, QueueOutcomeMetrics] = {}
    random_bootstrap: dict[str, QueueBootstrapResult] = {}

    for record in eligibility.records:
        output_rows["label_eligibility"].append(
            {"unit_id": unit_id, **asdict(record)}
        )
    for method_id, method_actions in actions.items():
        is_random = method_id.startswith("RandomSingleton__seed_")
        if not eligibility.primary_rare_labels:
            if not is_random:
                point[method_id] = None
                bootstrap[method_id] = QueueBootstrapResult(
                    np.full(replicates, np.nan),
                    np.full(replicates, np.nan),
                )
            continue
        metrics = evaluate_action_queue(
            method_actions,
            outcomes,
            primary_rare_labels=eligibility.primary_rare_labels,
            common_labels=eligibility.common_labels,
            directfine_action_count=directfine_count,
            budget_fractions=budgets,
        )
        boot = queue_bootstrap_auc(
            method_actions,
            outcomes,
            group_to_donor,
            donors=donors,
            donor_weights=weights,
            primary_rare_labels=eligibility.primary_rare_labels,
            common_labels=eligibility.common_labels,
            directfine_action_count=directfine_count,
            budget_fractions=budgets,
        )
        if is_random:
            random_point[method_id] = metrics
            random_bootstrap[method_id] = boot
        else:
            point[method_id] = metrics
            bootstrap[method_id] = boot
        output_rows["method_metrics"].append(
            {
                "unit_id": unit_id,
                "method_id": method_id,
                "primary_rare_label_count": len(eligibility.primary_rare_labels),
                "common_label_count": len(eligibility.common_labels),
                "macro_primary_rare_recall_auc": metrics.macro_primary_rare_recall_auc,
                "macro_common_recall_auc": metrics.macro_common_recall_auc,
                "cell_weighted_action_purity": metrics.cell_weighted_action_purity,
                "cell_weighted_action_normalized_entropy": (
                    metrics.cell_weighted_action_normalized_entropy
                ),
            }
        )
        for index, budget in enumerate(metrics.budget_fractions):
            output_rows["budget_curves"].append(
                {
                    "unit_id": unit_id,
                    "method_id": method_id,
                    "budget_fraction": budget,
                    "budget_actions": metrics.budget_actions[index],
                    "primary_rare_recall": metrics.primary_rare_recall[index],
                    "common_recall": metrics.common_recall[index],
                    "rare_cell_recall": metrics.rare_cell_recall[index],
                    "rare_cell_enrichment": metrics.rare_cell_enrichment[index],
                }
            )

    if eligibility.primary_rare_labels:
        random_ids = sorted(
            random_point,
            key=lambda value: int(value.rsplit("_", 1)[1]),
        )
        if len(random_ids) != 100:
            raise RuntimeError(f"RandomSingleton replicate count changed: {unit_id}")
        random_rare = np.mean(
            np.stack([random_bootstrap[key].rare_auc for key in random_ids]),
            axis=0,
        )
        random_common = np.mean(
            np.stack([random_bootstrap[key].common_auc for key in random_ids]),
            axis=0,
        )
        random_mean = QueueBootstrapResult(random_rare, random_common)
        bootstrap["RandomSingleton_mean100"] = random_mean
        rare_auc = float(
            np.mean(
                [
                    random_point[key].macro_primary_rare_recall_auc
                    for key in random_ids
                ]
            )
        )
        common_auc = float(
            np.mean(
                [random_point[key].macro_common_recall_auc for key in random_ids]
            )
        )
        output_rows["method_metrics"].append(
            {
                "unit_id": unit_id,
                "method_id": "RandomSingleton_mean100",
                "primary_rare_label_count": len(eligibility.primary_rare_labels),
                "common_label_count": len(eligibility.common_labels),
                "macro_primary_rare_recall_auc": rare_auc,
                "macro_common_recall_auc": common_auc,
                "cell_weighted_action_purity": float(
                    np.mean(
                        [random_point[key].cell_weighted_action_purity for key in random_ids]
                    )
                ),
                "cell_weighted_action_normalized_entropy": float(
                    np.mean(
                        [
                            random_point[key].cell_weighted_action_normalized_entropy
                            for key in random_ids
                        ]
                    )
                ),
            }
        )
        for index, budget in enumerate(budgets):
            output_rows["budget_curves"].append(
                {
                    "unit_id": unit_id,
                    "method_id": "RandomSingleton_mean100",
                    "budget_fraction": budget,
                    "budget_actions": directfine_count * budget,
                    "primary_rare_recall": float(
                        np.mean(
                            [
                                random_point[key].primary_rare_recall[index]
                                for key in random_ids
                            ]
                        )
                    ),
                    "common_recall": float(
                        np.mean(
                            [
                                random_point[key].common_recall[index]
                                for key in random_ids
                            ]
                        )
                    ),
                    "rare_cell_recall": float(
                        np.mean(
                            [
                                random_point[key].rare_cell_recall[index]
                                for key in random_ids
                            ]
                        )
                    ),
                    "rare_cell_enrichment": float(
                        np.mean(
                            [
                                random_point[key].rare_cell_enrichment[index]
                                for key in random_ids
                            ]
                        )
                    ),
                }
            )
        point["RandomSingleton_mean100"] = None
        output_rows["fold_inventory"].append(
            {
                "unit_id": unit_id,
                "query_population_cells": len(population),
                "selected_query_cells": len(selected),
                "query_donors": len(donors),
                "semantic_groups": len(group_to_donor),
                "primary_rare_labels": len(eligibility.primary_rare_labels),
                "secondary_rare_labels": len(eligibility.secondary_rare_labels),
                "common_labels": len(eligibility.common_labels),
            }
        )
    else:
        output_rows["fold_inventory"].append(
            {
                "unit_id": unit_id,
                "query_population_cells": len(population),
                "selected_query_cells": len(selected),
                "query_donors": len(donors),
                "semantic_groups": len(group_to_donor),
                "primary_rare_labels": 0,
                "secondary_rare_labels": len(eligibility.secondary_rare_labels),
                "common_labels": len(eligibility.common_labels),
            }
        )
    if eligibility.primary_rare_labels and any(key not in bootstrap for key in primary_ids):
        raise RuntimeError(f"registered family method is missing: {unit_id}")
    return UnitResult(
        unit_id=unit_id,
        eligibility=eligibility,
        point=point,
        bootstrap=bootstrap,
        random_point=random_point,
        random_bootstrap=random_bootstrap,
    )


def point_value(
    unit: UnitResult,
    method_id: str,
    endpoint: str,
    output_rows: Mapping[str, list[dict[str, object]]],
) -> float:
    if method_id == "RandomSingleton_mean100":
        rows = [
            row
            for row in output_rows["method_metrics"]
            if row["unit_id"] == unit.unit_id and row["method_id"] == method_id
        ]
        return float(rows[0][endpoint])
    metrics = unit.point[method_id]
    if metrics is None:
        return float("nan")
    return float(getattr(metrics, endpoint))


def two_sided_p(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(finite)):
        return float("nan")
    lower = (np.count_nonzero(finite <= 0.0) + 1) / (len(finite) + 1)
    upper = (np.count_nonzero(finite >= 0.0) + 1) / (len(finite) + 1)
    return float(min(1.0, 2.0 * min(lower, upper)))


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    finite = [(key, value) for key, value in p_values.items() if np.isfinite(value)]
    ordered = sorted(finite, key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {key: float("nan") for key in p_values}
    running = 0.0
    count = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        running = max(running, (count - rank) * value)
        adjusted[key] = min(1.0, running)
    return adjusted


def main() -> None:
    started = time.perf_counter()
    structural = verify_lock_and_release()
    config = read_json(CONFIG_PATH)
    units = ["C19_F1", "C19_F2", "C19_F3", "C19_F4"]
    output_rows: dict[str, list[dict[str, object]]] = {
        "fold_inventory": [],
        "label_eligibility": [],
        "method_metrics": [],
        "budget_curves": [],
        "fold_contrasts": [],
        "aggregate_contrasts": [],
    }
    results = [evaluate_unit(unit, config, output_rows) for unit in units]
    STAGE.mkdir(parents=True, exist_ok=False)
    bootstrap_root = STAGE / "bootstrap"
    bootstrap_root.mkdir()
    family_ids = [
        "scRIVE",
        "FacilityLocation",
        "DirectFine",
        "EntropyQueue",
        "CoreSetKCenter",
        "GreedyLargest",
        "RandomSingleton_mean100",
    ]
    all_nonempty = all(result.eligibility.primary_rare_labels for result in results)
    aggregate_bootstrap: dict[str, QueueBootstrapResult] = {}
    if all_nonempty:
        for method_id in family_ids:
            rare = np.mean(
                np.stack([result.bootstrap[method_id].rare_auc for result in results]),
                axis=0,
            )
            common = np.mean(
                np.stack([result.bootstrap[method_id].common_auc for result in results]),
                axis=0,
            )
            aggregate_bootstrap[method_id] = QueueBootstrapResult(rare, common)
            np.save(bootstrap_root / f"aggregate__{method_id}__rare.npy", rare)
            np.save(bootstrap_root / f"aggregate__{method_id}__common.npy", common)
            for result in results:
                np.save(
                    bootstrap_root / f"{result.unit_id}__{method_id}__rare.npy",
                    result.bootstrap[method_id].rare_auc,
                )
                np.save(
                    bootstrap_root / f"{result.unit_id}__{method_id}__common.npy",
                    result.bootstrap[method_id].common_auc,
                )
        for result in results:
            scrive_rare = point_value(
                result,
                "scRIVE",
                "macro_primary_rare_recall_auc",
                output_rows,
            )
            facility_rare = point_value(
                result,
                "FacilityLocation",
                "macro_primary_rare_recall_auc",
                output_rows,
            )
            scrive_common = point_value(
                result,
                "scRIVE",
                "macro_common_recall_auc",
                output_rows,
            )
            facility_common = point_value(
                result,
                "FacilityLocation",
                "macro_common_recall_auc",
                output_rows,
            )
            output_rows["fold_contrasts"].append(
                {
                    "unit_id": result.unit_id,
                    "rare_scRIVE": scrive_rare,
                    "rare_FacilityLocation": facility_rare,
                    "rare_difference": scrive_rare - facility_rare,
                    "common_scRIVE": scrive_common,
                    "common_FacilityLocation": facility_common,
                    "common_difference": scrive_common - facility_common,
                }
            )
        raw_p: dict[str, float] = {}
        aggregate_points: dict[str, tuple[float, float]] = {}
        for comparator in family_ids[1:]:
            rare_a = float(
                np.mean(
                    [
                        point_value(
                            result,
                            "scRIVE",
                            "macro_primary_rare_recall_auc",
                            output_rows,
                        )
                        for result in results
                    ]
                )
            )
            rare_b = float(
                np.mean(
                    [
                        point_value(
                            result,
                            comparator,
                            "macro_primary_rare_recall_auc",
                            output_rows,
                        )
                        for result in results
                    ]
                )
            )
            common_a = float(
                np.mean(
                    [
                        point_value(
                            result,
                            "scRIVE",
                            "macro_common_recall_auc",
                            output_rows,
                        )
                        for result in results
                    ]
                )
            )
            common_b = float(
                np.mean(
                    [
                        point_value(
                            result,
                            comparator,
                            "macro_common_recall_auc",
                            output_rows,
                        )
                        for result in results
                    ]
                )
            )
            rare_diff = (
                aggregate_bootstrap["scRIVE"].rare_auc
                - aggregate_bootstrap[comparator].rare_auc
            )
            common_diff = (
                aggregate_bootstrap["scRIVE"].common_auc
                - aggregate_bootstrap[comparator].common_auc
            )
            rare_low, rare_high = np.quantile(rare_diff, (0.025, 0.975))
            common_low, common_high = np.quantile(common_diff, (0.025, 0.975))
            key = f"rare_vs_{comparator}"
            raw_p[key] = two_sided_p(rare_diff)
            aggregate_points[comparator] = (rare_a - rare_b, common_a - common_b)
            output_rows["aggregate_contrasts"].append(
                {
                    "comparator": comparator,
                    "rare_scRIVE": rare_a,
                    "rare_comparator": rare_b,
                    "rare_difference": rare_a - rare_b,
                    "rare_ci_low": float(rare_low),
                    "rare_ci_high": float(rare_high),
                    "rare_p_value": raw_p[key],
                    "rare_holm_p_value": "PENDING",
                    "common_scRIVE": common_a,
                    "common_comparator": common_b,
                    "common_difference": common_a - common_b,
                    "common_ci_low": float(common_low),
                    "common_ci_high": float(common_high),
                    "common_p_value": two_sided_p(common_diff),
                }
            )
        adjusted = holm_adjust(raw_p)
        for row in output_rows["aggregate_contrasts"]:
            row["rare_holm_p_value"] = adjusted[f"rare_vs_{row['comparator']}"]
        facility_row = next(
            row
            for row in output_rows["aggregate_contrasts"]
            if row["comparator"] == "FacilityLocation"
        )
        gate_checks = {
            "all_four_folds_nonempty_primary_rare_set": True,
            "each_fold_rare_difference_at_least_zero": all(
                float(row["rare_difference"]) >= 0.0
                for row in output_rows["fold_contrasts"]
            ),
            "each_fold_common_difference_exceeds_minus_0_02": all(
                float(row["common_difference"]) > -0.02
                for row in output_rows["fold_contrasts"]
            ),
            "aggregate_rare_point_difference_positive": float(
                facility_row["rare_difference"]
            )
            > 0.0,
            "aggregate_rare_lower_95_positive": float(facility_row["rare_ci_low"])
            > 0.0,
            "aggregate_common_lower_95_above_minus_0_02": float(
                facility_row["common_ci_low"]
            )
            > -0.02,
            "structural_and_firewall_certificates_pass": bool(
                structural["sealed_value_release_authorized"]
            ),
        }
    else:
        gate_checks = {
            "all_four_folds_nonempty_primary_rare_set": False,
            "each_fold_rare_difference_at_least_zero": False,
            "each_fold_common_difference_exceeds_minus_0_02": False,
            "aggregate_rare_point_difference_positive": False,
            "aggregate_rare_lower_95_positive": False,
            "aggregate_common_lower_95_above_minus_0_02": False,
            "structural_and_firewall_certificates_pass": bool(
                structural["sealed_value_release_authorized"]
            ),
        }
    files = {
        "fold_inventory.tsv.gz": (
            output_rows["fold_inventory"],
            list(output_rows["fold_inventory"][0]),
        ),
        "label_eligibility.tsv.gz": (
            output_rows["label_eligibility"],
            list(output_rows["label_eligibility"][0]),
        ),
        "method_metrics.tsv.gz": (
            output_rows["method_metrics"],
            list(output_rows["method_metrics"][0])
            if output_rows["method_metrics"]
            else ["unit_id", "method_id"],
        ),
        "budget_curves.tsv.gz": (
            output_rows["budget_curves"],
            list(output_rows["budget_curves"][0])
            if output_rows["budget_curves"]
            else ["unit_id", "method_id"],
        ),
        "fold_contrasts.tsv.gz": (
            output_rows["fold_contrasts"],
            list(output_rows["fold_contrasts"][0])
            if output_rows["fold_contrasts"]
            else ["unit_id"],
        ),
        "aggregate_contrasts.tsv.gz": (
            output_rows["aggregate_contrasts"],
            list(output_rows["aggregate_contrasts"][0])
            if output_rows["aggregate_contrasts"]
            else ["comparator"],
        ),
    }
    for name, (rows, fields) in files.items():
        write_tsv_gz(STAGE / name, rows, fields)
    passed = all(gate_checks.values())
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "GO_C19_FRESH_EXTERNAL_CONFIRMATION_GATE_MET"
            if passed
            else "STOP_C19_FRESH_EXTERNAL_CONFIRMATION_GATE_NOT_MET"
        ),
        "public_method_name": "scRIVE",
        "dataset_id": "C19",
        "execution_units": units,
        "gate_checks": gate_checks,
        "primary_comparator": "FacilityLocation",
        "bootstrap_replicates": int(config["bootstrap"]["replicates"]),
        "outcome_values_released": True,
        "post_release_method_or_threshold_change_permitted": False,
        "negative_evidence_retained": True,
        "structural_go_sha256": sha256(STRUCTURAL_GO),
        "execution_pipeline_lock_sha256": sha256(EXECUTION_LOCK),
        "outcome_config_sha256": sha256(CONFIG_PATH),
        "runtime_seconds": time.perf_counter() - started,
        "artifact_hashes": {
            path.relative_to(STAGE).as_posix(): sha256(path)
            for path in sorted(STAGE.rglob("*"))
            if path.is_file()
        },
    }
    write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(
        json.dumps(
            {
                "decision": receipt["decision"],
                "gate_checks": gate_checks,
                "runtime_seconds": receipt["runtime_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
