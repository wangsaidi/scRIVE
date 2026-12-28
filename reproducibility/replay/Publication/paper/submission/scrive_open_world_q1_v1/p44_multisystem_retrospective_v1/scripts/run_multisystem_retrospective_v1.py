"""Evaluate the locked scRIVE queue on archived P34 multisystem states."""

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
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P34 = Q1_ROOT / "p34_clean_empirical_rebuild_v1"
P39 = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P41 = Q1_ROOT / "p41_donor_robust_submodular_queue_v1"
P42 = Q1_ROOT / "p42_uniform_donor_robust_queue_v1"
P43 = Q1_ROOT / "p43_fresh_external_validation_oral_v1"
for candidate in (P42 / "src", P41 / "src", P39, P39 / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from pipeline.outcome_evaluation_v1 import (  # noqa: E402
    QueueBootstrapResult,
    build_group_outcomes,
    donor_bootstrap_weights,
    queue_bootstrap_auc,
)
from scrive.evaluation import (  # noqa: E402
    LabelEligibility,
    QueueOutcomeMetrics,
    classify_query_labels,
    evaluate_action_queue,
)
from scrive.partition import ReviewAction  # noqa: E402
from scrive_p42.method import build_scrive_order  # noqa: E402


PLAN_ROOT = P34 / "data" / "selector_plans_v3_1"
PRIVATE_ROOT = P34 / "data" / "private_outcomes_v3"
METHOD_LOCK = P42 / "locks" / "scrive_method_lock_v1.json"
CONFIG_PATH = P43 / "config" / "outcome_evaluation_registry_v1.json"
PROTOCOL = ROOT / "RETROSPECTIVE_ROBUSTNESS_PROTOCOL.md"
OUTPUT = ROOT / "artifacts" / "multisystem_retrospective_v1"
STAGE = ROOT / "artifacts" / ".multisystem_retrospective_v1.staging"
UNIT_TO_DATASET = {
    "C09": "adult_kidney",
    "C11": "immune_atlas",
    "C14": "skeletal_muscle",
    "C17_F1": "adult_heart",
    "C17_F2": "adult_heart",
    "C17_F3": "adult_heart",
    "C17_F4": "adult_heart",
}
FAMILY_METHODS = (
    "scRIVE",
    "FacilityLocation",
    "DirectFine",
    "EntropyQueue",
    "CoreSetKCenter",
    "GreedyLargest",
    "RandomSingleton_mean100",
)
RANDOM_SEEDS = tuple(range(2026110701, 2026110801))


@dataclass(frozen=True)
class UnitResult:
    unit_id: str
    dataset_id: str
    eligibility: LabelEligibility
    point: Mapping[str, QueueOutcomeMetrics]
    bootstrap: Mapping[str, QueueBootstrapResult]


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
    fields: Sequence[str] | None = None,
) -> None:
    selected = list(fields or rows[0].keys())
    memory = io.BytesIO()
    with gzip.GzipFile(fileobj=memory, mode="wb", mtime=0, filename="") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=selected, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(memory.getvalue())


def parse_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"invalid boolean: {value}")


def read_actions(path: Path) -> tuple[ReviewAction, ...]:
    def optional(value: str) -> float | None:
        return None if value == "" else float(value)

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
            minimum_affinity=optional(row["minimum_affinity"]),
            mean_affinity=optional(row["mean_affinity"]),
            mean_quality=float(row["mean_quality"]),
            mean_stability=float(row["mean_stability"]),
            review_priority=float(row["review_priority"]),
            forced_individual=parse_bool(row["forced_individual"]),
        )
        for row in read_tsv_gz(path)
    )


def verify_method_lock() -> dict[str, Any]:
    lock = read_json(METHOD_LOCK)
    if lock.get("decision") != (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    ):
        raise RuntimeError("P42 method lock changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = Q1_ROOT / str(relative)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"method-locked file changed: {relative}")
    return lock


def plan_paths(unit_root: Path) -> dict[str, Path]:
    manifest = read_json(unit_root / "unit_manifest.json")
    output: dict[str, Path] = {}
    for row in manifest["plans"]:
        output[str(row["plan_id"])] = unit_root / str(row["actions_relative_path"])
    return output


def reorder_actions(
    templates: Mapping[str, ReviewAction], ordered_ids: Sequence[str]
) -> tuple[ReviewAction, ...]:
    ids = tuple(map(str, ordered_ids))
    if len(ids) != len(templates) or set(ids) != set(templates):
        raise RuntimeError("singleton order does not cover every group")
    return tuple(
        replace(templates[group_id], action_rank=rank)
        for rank, group_id in enumerate(ids, start=1)
    )


def eligibility_for(
    population: Sequence[Mapping[str, str]], config: dict[str, Any]
) -> LabelEligibility:
    values = config["rare_state_thresholds"]
    return classify_query_labels(
        [row["author_label"] for row in population],
        [row["donor_id"] for row in population],
        technical_labels=config["technical_label_policy"]["excluded_exact_values"],
        primary_minimum_prevalence=float(values["primary_minimum_prevalence"]),
        primary_maximum_prevalence=float(values["primary_maximum_prevalence"]),
        primary_minimum_cells=int(values["primary_minimum_cells"]),
        primary_minimum_donors=int(values["primary_minimum_donors"]),
        primary_minimum_recurrent_donors=int(
            values["primary_minimum_recurrent_donors"]
        ),
        minimum_cells_per_recurrent_donor=int(
            values["primary_minimum_cells_per_recurrent_donor"]
        ),
        secondary_minimum_prevalence=float(
            values["secondary_minimum_prevalence"]
        ),
        secondary_maximum_prevalence=float(
            values["secondary_maximum_prevalence"]
        ),
        secondary_minimum_cells=int(values["secondary_minimum_cells"]),
    )


def metric_row(
    unit_id: str,
    dataset_id: str,
    method_id: str,
    metrics: QueueOutcomeMetrics,
    eligibility: LabelEligibility,
) -> dict[str, object]:
    return {
        "unit_id": unit_id,
        "dataset_id": dataset_id,
        "method_id": method_id,
        "primary_rare_label_count": len(eligibility.primary_rare_labels),
        "common_label_count": len(eligibility.common_labels),
        "macro_primary_rare_recall_auc": metrics.macro_primary_rare_recall_auc,
        "macro_common_recall_auc": metrics.macro_common_recall_auc,
    }


def evaluate_unit(
    unit_id: str,
    config: dict[str, Any],
    rows: dict[str, list[dict[str, object]]],
    inputs: dict[str, str],
) -> UnitResult:
    dataset_id = UNIT_TO_DATASET[unit_id]
    unit_root = PLAN_ROOT / unit_id
    private_root = PRIVATE_ROOT / unit_id
    paths = plan_paths(unit_root)
    required_plans = ("FacilityLocation", "DirectFine", "EntropyQueue", "CoreSetKCenter")
    if any(name not in paths for name in required_plans):
        raise RuntimeError(f"archived comparator is absent: {unit_id}")
    relevant_inputs = [
        unit_root / "unit_manifest.json",
        unit_root / "group_evidence.tsv.gz",
        unit_root / "group_sqrt_probabilities.npy",
        unit_root / "query_group_membership.tsv.gz",
        private_root / "private_manifest.json",
        private_root / "query_population_outcomes.tsv.gz",
        *(paths[name] for name in required_plans),
    ]
    inputs.update(
        {
            path.relative_to(Q1_ROOT).as_posix(): sha256(path)
            for path in relevant_inputs
        }
    )
    group_rows = read_tsv_gz(unit_root / "group_evidence.tsv.gz")
    roots = np.load(
        unit_root / "group_sqrt_probabilities.npy", allow_pickle=False
    )
    probabilities = np.square(np.asarray(roots, dtype=np.float64))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    group_ids = tuple(row["group_id"] for row in group_rows)
    group_sizes = np.asarray([int(row["group_size"]) for row in group_rows])
    donor_ids = tuple(row["donor_id"] for row in group_rows)
    if len(probabilities) != len(group_rows):
        raise RuntimeError(f"group probability rows differ: {unit_id}")
    facility = read_actions(paths["FacilityLocation"])
    templates = {action.group_ids[0]: action for action in facility}
    if set(templates) != set(group_ids):
        raise RuntimeError(f"FacilityLocation template coverage differs: {unit_id}")
    plan = build_scrive_order(probabilities, group_sizes, group_ids, donor_ids)
    reverse = build_scrive_order(
        probabilities[::-1],
        group_sizes[::-1],
        tuple(reversed(group_ids)),
        tuple(reversed(donor_ids)),
    )
    ordered_ids = tuple(group_ids[index] for index in plan.order_indices)
    reversed_ids_source = tuple(reversed(group_ids))
    reverse_ids = tuple(
        reversed_ids_source[index] for index in reverse.order_indices
    )
    replay = ordered_ids == reverse_ids and (
        plan.certificate.sequence_sha256 == reverse.certificate.sequence_sha256
    )
    if not replay:
        raise RuntimeError(f"P42 reverse replay failed: {unit_id}")
    actions: dict[str, tuple[ReviewAction, ...]] = {
        "scRIVE": reorder_actions(templates, ordered_ids),
        "FacilityLocation": facility,
        "DirectFine": read_actions(paths["DirectFine"]),
        "EntropyQueue": read_actions(paths["EntropyQueue"]),
        "CoreSetKCenter": read_actions(paths["CoreSetKCenter"]),
        "GreedyLargest": reorder_actions(
            templates,
            [
                row["group_id"]
                for row in sorted(
                    group_rows,
                    key=lambda row: (-int(row["group_size"]), row["group_id"]),
                )
            ],
        ),
    }
    population = read_tsv_gz(private_root / "query_population_outcomes.tsv.gz")
    selected = sorted(
        (row for row in population if row["selected_for_evaluation"] == "1"),
        key=lambda row: int(row["evaluation_query_row"]),
    )
    membership = sorted(
        read_tsv_gz(unit_root / "query_group_membership.tsv.gz"),
        key=lambda row: int(row["query_row"]),
    )
    eligibility = eligibility_for(population, config)
    if not eligibility.primary_rare_labels:
        raise RuntimeError(f"primary rare endpoint is not estimable: {unit_id}")
    outcomes = build_group_outcomes(membership, selected, label_field="author_label")
    group_to_donor = {row["group_id"]: row["donor_id"] for row in group_rows}
    budgets = tuple(map(float, config["action_budgets"]))
    replicates = int(config["bootstrap"]["replicates"])
    unit_seed = 20261107 + int(hashlib.sha256(unit_id.encode()).hexdigest()[:8], 16) % 1000000
    donors, weights = donor_bootstrap_weights(
        [row["donor_id"] for row in population],
        replicates=replicates,
        seed=unit_seed,
    )
    directfine_count = len(outcomes)
    point: dict[str, QueueOutcomeMetrics] = {}
    bootstrap: dict[str, QueueBootstrapResult] = {}
    for method_id, method_actions in actions.items():
        point[method_id] = evaluate_action_queue(
            method_actions,
            outcomes,
            primary_rare_labels=eligibility.primary_rare_labels,
            common_labels=eligibility.common_labels,
            directfine_action_count=directfine_count,
            budget_fractions=budgets,
        )
        bootstrap[method_id] = queue_bootstrap_auc(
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
    random_points: list[QueueOutcomeMetrics] = []
    random_bootstraps: list[QueueBootstrapResult] = []
    canonical_ids = np.asarray(sorted(group_ids), dtype=object)
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        random_actions = reorder_actions(
            templates, tuple(map(str, canonical_ids[rng.permutation(len(canonical_ids))]))
        )
        metrics = evaluate_action_queue(
            random_actions,
            outcomes,
            primary_rare_labels=eligibility.primary_rare_labels,
            common_labels=eligibility.common_labels,
            directfine_action_count=directfine_count,
            budget_fractions=budgets,
        )
        boot = queue_bootstrap_auc(
            random_actions,
            outcomes,
            group_to_donor,
            donors=donors,
            donor_weights=weights,
            primary_rare_labels=eligibility.primary_rare_labels,
            common_labels=eligibility.common_labels,
            directfine_action_count=directfine_count,
            budget_fractions=budgets,
        )
        random_points.append(metrics)
        random_bootstraps.append(boot)
        rows["random_seed_metrics"].append(
            {
                "unit_id": unit_id,
                "dataset_id": dataset_id,
                "seed": seed,
                "rare_auc": metrics.macro_primary_rare_recall_auc,
                "common_auc": metrics.macro_common_recall_auc,
            }
        )
    random_rare = np.mean(
        np.stack([value.rare_auc for value in random_bootstraps]), axis=0
    )
    random_common = np.mean(
        np.stack([value.common_auc for value in random_bootstraps]), axis=0
    )
    bootstrap["RandomSingleton_mean100"] = QueueBootstrapResult(
        random_rare, random_common
    )
    template_metric = random_points[0]
    point["RandomSingleton_mean100"] = replace(
        template_metric,
        primary_rare_recall=tuple(
            np.mean(
                np.asarray([value.primary_rare_recall for value in random_points]),
                axis=0,
            )
        ),
        common_recall=tuple(
            np.mean(
                np.asarray([value.common_recall for value in random_points]), axis=0
            )
        ),
        rare_cell_recall=tuple(
            np.mean(
                np.asarray([value.rare_cell_recall for value in random_points]),
                axis=0,
            )
        ),
        rare_cell_enrichment=tuple(
            np.mean(
                np.asarray([value.rare_cell_enrichment for value in random_points]),
                axis=0,
            )
        ),
        macro_primary_rare_recall_auc=float(
            np.mean([value.macro_primary_rare_recall_auc for value in random_points])
        ),
        macro_common_recall_auc=float(
            np.mean([value.macro_common_recall_auc for value in random_points])
        ),
        cell_weighted_action_purity=float(
            np.mean([value.cell_weighted_action_purity for value in random_points])
        ),
        cell_weighted_action_normalized_entropy=float(
            np.mean(
                [value.cell_weighted_action_normalized_entropy for value in random_points]
            )
        ),
    )
    for record in eligibility.records:
        rows["label_eligibility"].append(
            {"unit_id": unit_id, "dataset_id": dataset_id, **asdict(record)}
        )
    for method_id in FAMILY_METHODS:
        metrics = point[method_id]
        rows["unit_metrics"].append(
            metric_row(unit_id, dataset_id, method_id, metrics, eligibility)
        )
        for index, budget in enumerate(metrics.budget_fractions):
            rows["budget_curves"].append(
                {
                    "unit_id": unit_id,
                    "dataset_id": dataset_id,
                    "method_id": method_id,
                    "budget_fraction": budget,
                    "primary_rare_recall": metrics.primary_rare_recall[index],
                    "common_recall": metrics.common_recall[index],
                    "rare_cell_recall": metrics.rare_cell_recall[index],
                    "rare_cell_enrichment": metrics.rare_cell_enrichment[index],
                }
            )
    rows["unit_inventory"].append(
        {
            "unit_id": unit_id,
            "dataset_id": dataset_id,
            "query_population_cells": len(population),
            "selected_query_cells": len(selected),
            "query_donors": len(donors),
            "semantic_groups": len(group_rows),
            "primary_rare_labels": len(eligibility.primary_rare_labels),
            "common_labels": len(eligibility.common_labels),
            "scRIVE_reverse_replay_pass": replay,
        }
    )
    return UnitResult(unit_id, dataset_id, eligibility, point, bootstrap)


def summarize(results: Sequence[UnitResult], rows: dict[str, list[dict[str, object]]]) -> None:
    by_dataset: dict[str, list[UnitResult]] = {}
    for result in results:
        by_dataset.setdefault(result.dataset_id, []).append(result)
    dataset_bootstrap: dict[str, dict[str, QueueBootstrapResult]] = {}
    dataset_point: dict[str, dict[str, tuple[float, float]]] = {}
    for dataset_id, units in sorted(by_dataset.items()):
        dataset_bootstrap[dataset_id] = {}
        dataset_point[dataset_id] = {}
        for method_id in FAMILY_METHODS:
            rare_boot = np.mean(
                np.stack([unit.bootstrap[method_id].rare_auc for unit in units]),
                axis=0,
            )
            common_boot = np.mean(
                np.stack([unit.bootstrap[method_id].common_auc for unit in units]),
                axis=0,
            )
            rare_point = float(
                np.mean(
                    [unit.point[method_id].macro_primary_rare_recall_auc for unit in units]
                )
            )
            common_point = float(
                np.mean([unit.point[method_id].macro_common_recall_auc for unit in units])
            )
            dataset_bootstrap[dataset_id][method_id] = QueueBootstrapResult(
                rare_boot, common_boot
            )
            dataset_point[dataset_id][method_id] = (rare_point, common_point)
            rows["dataset_metrics"].append(
                {
                    "dataset_id": dataset_id,
                    "method_id": method_id,
                    "unit_count": len(units),
                    "rare_auc": rare_point,
                    "common_auc": common_point,
                }
            )
        rare_diff = (
            dataset_bootstrap[dataset_id]["scRIVE"].rare_auc
            - dataset_bootstrap[dataset_id]["FacilityLocation"].rare_auc
        )
        common_diff = (
            dataset_bootstrap[dataset_id]["scRIVE"].common_auc
            - dataset_bootstrap[dataset_id]["FacilityLocation"].common_auc
        )
        rare_low, rare_high = np.quantile(rare_diff, (0.025, 0.975))
        common_low, common_high = np.quantile(common_diff, (0.025, 0.975))
        rows["dataset_contrasts"].append(
            {
                "dataset_id": dataset_id,
                "rare_difference": dataset_point[dataset_id]["scRIVE"][0]
                - dataset_point[dataset_id]["FacilityLocation"][0],
                "rare_ci_low": float(rare_low),
                "rare_ci_high": float(rare_high),
                "common_difference": dataset_point[dataset_id]["scRIVE"][1]
                - dataset_point[dataset_id]["FacilityLocation"][1],
                "common_ci_low": float(common_low),
                "common_ci_high": float(common_high),
            }
        )
    for method_id in FAMILY_METHODS:
        rare = np.mean(
            np.stack(
                [dataset_bootstrap[key][method_id].rare_auc for key in sorted(by_dataset)]
            ),
            axis=0,
        )
        common = np.mean(
            np.stack(
                [dataset_bootstrap[key][method_id].common_auc for key in sorted(by_dataset)]
            ),
            axis=0,
        )
        rare_point = float(
            np.mean(
                [dataset_point[key][method_id][0] for key in sorted(by_dataset)]
            )
        )
        common_point = float(
            np.mean(
                [dataset_point[key][method_id][1] for key in sorted(by_dataset)]
            )
        )
        rows["suite_metrics"].append(
            {
                "method_id": method_id,
                "dataset_count": len(by_dataset),
                "rare_auc": rare_point,
                "common_auc": common_point,
            }
        )
        if method_id == "scRIVE":
            scrive_rare, scrive_common = rare, common
            scrive_point = rare_point, common_point
    for comparator in FAMILY_METHODS[1:]:
        rare = np.mean(
            np.stack(
                [dataset_bootstrap[key][comparator].rare_auc for key in sorted(by_dataset)]
            ),
            axis=0,
        )
        common = np.mean(
            np.stack(
                [dataset_bootstrap[key][comparator].common_auc for key in sorted(by_dataset)]
            ),
            axis=0,
        )
        comparator_point = next(
            row for row in rows["suite_metrics"] if row["method_id"] == comparator
        )
        rare_diff = scrive_rare - rare
        common_diff = scrive_common - common
        rare_low, rare_high = np.quantile(rare_diff, (0.025, 0.975))
        common_low, common_high = np.quantile(common_diff, (0.025, 0.975))
        rows["suite_contrasts"].append(
            {
                "comparator": comparator,
                "rare_difference": scrive_point[0] - float(comparator_point["rare_auc"]),
                "rare_ci_low": float(rare_low),
                "rare_ci_high": float(rare_high),
                "common_difference": scrive_point[1]
                - float(comparator_point["common_auc"]),
                "common_ci_low": float(common_low),
                "common_ci_high": float(common_high),
            }
        )


def evaluate_unit_worker(
    unit_id: str, config: dict[str, Any]
) -> tuple[
    str,
    UnitResult,
    dict[str, list[dict[str, object]]],
    dict[str, str],
]:
    local_rows: dict[str, list[dict[str, object]]] = {
        "unit_inventory": [],
        "label_eligibility": [],
        "unit_metrics": [],
        "budget_curves": [],
        "random_seed_metrics": [],
    }
    local_inputs: dict[str, str] = {}
    result = evaluate_unit(unit_id, config, local_rows, local_inputs)
    return unit_id, result, local_rows, local_inputs


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("retrospective output exists; refusing to overwrite")
    started = time.perf_counter()
    method_lock = verify_method_lock()
    config = read_json(CONFIG_PATH)
    rows: dict[str, list[dict[str, object]]] = {
        "unit_inventory": [],
        "label_eligibility": [],
        "unit_metrics": [],
        "budget_curves": [],
        "random_seed_metrics": [],
        "dataset_metrics": [],
        "dataset_contrasts": [],
        "suite_metrics": [],
        "suite_contrasts": [],
    }
    inputs: dict[str, str] = {
        PROTOCOL.relative_to(Q1_ROOT).as_posix(): sha256(PROTOCOL),
        METHOD_LOCK.relative_to(Q1_ROOT).as_posix(): sha256(METHOD_LOCK),
        CONFIG_PATH.relative_to(Q1_ROOT).as_posix(): sha256(CONFIG_PATH),
    }
    unit_order = tuple(UNIT_TO_DATASET)
    completed: dict[
        str,
        tuple[
            UnitResult,
            dict[str, list[dict[str, object]]],
            dict[str, str],
        ],
    ] = {}
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(evaluate_unit_worker, unit_id, config): unit_id
            for unit_id in unit_order
        }
        for future in as_completed(futures):
            unit_id, result, local_rows, local_inputs = future.result()
            completed[unit_id] = (result, local_rows, local_inputs)
    if set(completed) != set(unit_order):
        raise RuntimeError("one or more retrospective workers did not complete")
    results: list[UnitResult] = []
    for unit_id in unit_order:
        result, local_rows, local_inputs = completed[unit_id]
        results.append(result)
        for name, values in local_rows.items():
            rows[name].extend(values)
        inputs.update(local_inputs)
    summarize(results, rows)
    STAGE.mkdir(parents=True, exist_ok=False)
    for name, values in rows.items():
        write_tsv_gz(STAGE / f"{name}.tsv.gz", values)
    write_json(STAGE / "input_manifest.json", dict(sorted(inputs.items())))
    dataset_contrasts = rows["dataset_contrasts"]
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "COMPLETE_RETROSPECTIVE_MULTISYSTEM_ROBUSTNESS_NO_CONFIRMATORY_CLAIM",
        "public_method_name": "scRIVE",
        "analysis_role": "retrospective_descriptive_robustness",
        "dataset_count": len(set(UNIT_TO_DATASET.values())),
        "execution_unit_count": len(UNIT_TO_DATASET),
        "random_seed_count": len(RANDOM_SEEDS),
        "bootstrap_replicates": int(config["bootstrap"]["replicates"]),
        "dataset_rare_difference_nonnegative_count": sum(
            float(row["rare_difference"]) >= 0.0 for row in dataset_contrasts
        ),
        "dataset_common_difference_above_minus_0_02_count": sum(
            float(row["common_difference"]) > -0.02 for row in dataset_contrasts
        ),
        "method_parameter_changes": False,
        "confirmatory_claim_permitted": False,
        "negative_evidence_retained": True,
        "P42_method_lock_sha256": sha256(METHOD_LOCK),
        "method_lock_file_count": method_lock["locked_file_count"],
        "runtime_seconds": time.perf_counter() - started,
        "execution_workers": 4,
        "worker_numerical_threads": 1,
        "artifact_hashes": {
            path.relative_to(STAGE).as_posix(): sha256(path)
            for path in sorted(STAGE.rglob("*"))
            if path.is_file()
        },
    }
    write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
