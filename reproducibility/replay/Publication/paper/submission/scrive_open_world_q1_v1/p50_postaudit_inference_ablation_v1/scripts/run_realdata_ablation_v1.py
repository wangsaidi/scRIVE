"""Evaluate frozen-weight component ablations on the P43 oral dataset."""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P41_SRC = Q1_ROOT / "p41_donor_robust_submodular_queue_v1" / "src"
for candidate in (ROOT / "src", ROOT / "scripts", P41_SRC):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import diagnose_donor_endpoints_v1 as diagnostic  # noqa: E402
import run_postaudit_inference_v1 as base  # noqa: E402
from scrive.evaluation import evaluate_action_queue  # noqa: E402
from scrive.partition import ReviewAction  # noqa: E402
from scrive_p41 import build_donor_robust_facility_order  # noqa: E402
from scrive_p50.inference import holm_adjust  # noqa: E402


CONFIG_PATH = ROOT / "config" / "realdata_ablation_registry_v1.json"
OUTPUT = ROOT / "artifacts" / "realdata_ablation_v1"
STAGE = ROOT / "artifacts" / ".realdata_ablation_v1.staging"
WEIGHT_VARIANTS = {
    "Full_scRIVE": (0.5, 0.3, 0.2),
    "FacilityOnly": (1.0, 0.0, 0.0),
    "GlobalOnly": (0.0, 1.0, 0.0),
    "DonorOnly": (0.0, 0.0, 1.0),
    "FacilityGlobal": (0.625, 0.375, 0.0),
    "FacilityDonor": (5.0 / 7.0, 0.0, 2.0 / 7.0),
    "GlobalDonor": (0.0, 0.6, 0.4),
}
ROUND_ROBIN_VARIANTS = (
    "PredictedClassRoundRobin",
    "DonorClassRoundRobin",
)


def read_group_inputs(
    unit_id: str,
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    root = base.P43_PLAN_ROOT / unit_id
    rows = base.read_tsv_gz(root / "group_evidence.tsv.gz")
    probabilities = np.square(
        np.load(root / "group_sqrt_probabilities.npy").astype(np.float64)
    )
    sizes = np.asarray([float(row["group_size"]) for row in rows], dtype=np.float64)
    ids = tuple(row["group_id"] for row in rows)
    donors = tuple(row["donor_id"] for row in rows)
    if probabilities.shape[0] != len(rows):
        raise RuntimeError(f"group probability rows differ: {unit_id}")
    return rows, probabilities, sizes, ids, donors


def reorder_actions(
    template: Sequence[ReviewAction], ordered_ids: Sequence[str]
) -> tuple[ReviewAction, ...]:
    by_group = {action.group_ids[0]: action for action in template}
    if len(by_group) != len(template) or set(by_group) != set(ordered_ids):
        raise RuntimeError("ablation ordering does not cover every group once")
    return tuple(
        replace(by_group[group_id], action_rank=rank)
        for rank, group_id in enumerate(ordered_ids, start=1)
    )


def round_robin_order(
    variant: str,
    probabilities: np.ndarray,
    sizes: np.ndarray,
    ids: Sequence[str],
    donors: Sequence[str],
) -> tuple[str, ...]:
    predicted = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    class_mass = sizes @ probabilities
    class_rank = {
        class_index: rank
        for rank, class_index in enumerate(
            sorted(range(probabilities.shape[1]), key=lambda value: (class_mass[value], value))
        )
    }
    buckets: dict[tuple[object, ...], list[int]] = {}
    for index, class_index in enumerate(predicted):
        key = (
            (int(class_index),)
            if variant == "PredictedClassRoundRobin"
            else (int(class_index), str(donors[index]))
        )
        buckets.setdefault(key, []).append(index)
    for values in buckets.values():
        values.sort(
            key=lambda index: (-confidence[index], -sizes[index], str(ids[index]))
        )
    strata = sorted(
        buckets,
        key=lambda key: (class_rank[int(key[0])], *map(str, key[1:])),
    )
    output: list[str] = []
    offset = 0
    while len(output) < len(ids):
        emitted = False
        for key in strata:
            values = buckets[key]
            if offset < len(values):
                output.append(str(ids[values[offset]]))
                emitted = True
        if not emitted:
            raise RuntimeError("round-robin ordering stalled")
        offset += 1
    if len(output) != len(set(output)) or set(output) != set(ids):
        raise RuntimeError("round-robin ordering is incomplete")
    return tuple(output)


def build_queues(
    fold: base.FoldData,
) -> tuple[dict[str, tuple[ReviewAction, ...]], list[dict[str, object]]]:
    rows, probabilities, sizes, ids, donors = read_group_inputs(fold.unit_id)
    template = fold.plans["FacilityLocation"]
    queues: dict[str, tuple[ReviewAction, ...]] = {}
    build_rows: list[dict[str, object]] = []
    for variant, (facility_weight, global_weight, donor_weight) in WEIGHT_VARIANTS.items():
        started = time.perf_counter()
        plan = build_donor_robust_facility_order(
            probabilities,
            sizes,
            ids,
            donors,
            neighbor_count=32,
            rarity_exponent=0.0,
            global_class_weight=global_weight,
            donor_class_weight=donor_weight,
        )
        ordered_ids = tuple(ids[index] for index in plan.order_indices)
        queues[variant] = reorder_actions(template, ordered_ids)
        certificate = plan.certificate
        build_rows.append(
            {
                "unit_id": fold.unit_id,
                "variant": variant,
                "facility_weight": facility_weight,
                "global_class_weight": global_weight,
                "donor_class_weight": donor_weight,
                "runtime_seconds": time.perf_counter() - started,
                "sequence_sha256": certificate.sequence_sha256,
                "all_groups_emitted_once": certificate.all_groups_emitted_once,
                "objective_monotone": certificate.objective_monotone,
                "greedy_marginals_nonincreasing": certificate.greedy_marginals_nonincreasing,
            }
        )
    for variant in ROUND_ROBIN_VARIANTS:
        started = time.perf_counter()
        ordered_ids = round_robin_order(variant, probabilities, sizes, ids, donors)
        queues[variant] = reorder_actions(template, ordered_ids)
        build_rows.append(
            {
                "unit_id": fold.unit_id,
                "variant": variant,
                "facility_weight": "",
                "global_class_weight": "",
                "donor_class_weight": "",
                "runtime_seconds": time.perf_counter() - started,
                "sequence_sha256": "",
                "all_groups_emitted_once": True,
                "objective_monotone": "not_applicable",
                "greedy_marginals_nonincreasing": "not_applicable",
            }
        )
    frozen_ids = tuple(action.group_ids[0] for action in fold.plans["scRIVE"])
    rebuilt_ids = tuple(action.group_ids[0] for action in queues["Full_scRIVE"])
    if rebuilt_ids != frozen_ids:
        raise RuntimeError(f"full objective does not reproduce frozen scRIVE: {fold.unit_id}")
    return queues, build_rows


def exact_fold_sign_p(values: Sequence[float]) -> float:
    return base.exact_fold_sign_p(values)


def main() -> None:
    started = time.perf_counter()
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("real-data ablation output exists; refusing to overwrite")
    config = base.read_json(CONFIG_PATH)
    p43_config = base.read_json(base.P43_CONFIG)
    inference_config = base.read_json(base.CONFIG_PATH)
    budgets = tuple(map(float, inference_config["budget_fractions"]))
    folds = [base.load_fold(unit, p43_config) for unit in config["execution_units"]]
    queue_by_fold: dict[str, dict[str, tuple[ReviewAction, ...]]] = {}
    build_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    donor_rows: list[dict[str, object]] = []
    variants = tuple((*WEIGHT_VARIANTS, *ROUND_ROBIN_VARIANTS))
    for fold in folds:
        queues, current_build = build_queues(fold)
        queue_by_fold[fold.unit_id] = queues
        build_rows.extend(current_build)
        for variant, actions in queues.items():
            metrics = evaluate_action_queue(
                actions,
                fold.outcomes,
                primary_rare_labels=fold.eligibility.primary_rare_labels,
                common_labels=fold.eligibility.common_labels,
                directfine_action_count=len(fold.plans["DirectFine"]),
                budget_fractions=budgets,
            )
            fold_rows.append(
                {
                    "unit_id": fold.unit_id,
                    "variant": variant,
                    "macro_primary_rare_recall_auc": metrics.macro_primary_rare_recall_auc,
                    "macro_common_recall_auc": metrics.macro_common_recall_auc,
                }
            )
            for index, budget in enumerate(metrics.budget_fractions):
                curve_rows.append(
                    {
                        "unit_id": fold.unit_id,
                        "variant": variant,
                        "budget_fraction": budget,
                        "budget_actions": metrics.budget_actions[index],
                        "primary_rare_recall": metrics.primary_rare_recall[index],
                        "common_recall": metrics.common_recall[index],
                        "rare_cell_recall": metrics.rare_cell_recall[index],
                        "rare_cell_enrichment": metrics.rare_cell_enrichment[index],
                    }
                )
            for donor in fold.donors:
                for family, labels in (
                    ("primary_rare", fold.eligibility.primary_rare_labels),
                    ("common", fold.eligibility.common_labels),
                ):
                    values, _ = diagnostic.plan_donor_metrics(
                        actions, fold, donor, labels, budgets
                    )
                    donor_rows.append(
                        {
                            "unit_id": fold.unit_id,
                            "donor_id": donor,
                            "label_family": family,
                            "variant": variant,
                            **values,
                        }
                    )

    fold_lookup = {
        (row["unit_id"], row["variant"]): row for row in fold_rows
    }
    donor_lookup = {
        (row["unit_id"], row["donor_id"], row["label_family"], row["variant"]): row
        for row in donor_rows
    }
    contrast_rows: list[dict[str, object]] = []
    raw_donor_p: dict[str, float] = {}
    for variant_index, variant in enumerate(v for v in variants if v != "Full_scRIVE"):
        rare_fold_differences = [
            float(fold_lookup[(fold.unit_id, "Full_scRIVE")]["macro_primary_rare_recall_auc"])
            - float(fold_lookup[(fold.unit_id, variant)]["macro_primary_rare_recall_auc"])
            for fold in folds
        ]
        common_fold_differences = [
            float(fold_lookup[(fold.unit_id, "Full_scRIVE")]["macro_common_recall_auc"])
            - float(fold_lookup[(fold.unit_id, variant)]["macro_common_recall_auc"])
            for fold in folds
        ]
        for family_index, family in enumerate(("primary_rare", "common")):
            donor_differences = []
            for fold in folds:
                for donor in fold.donors:
                    full = float(
                        donor_lookup[(fold.unit_id, donor, family, "Full_scRIVE")][
                            "budget_auc"
                        ]
                    )
                    other = float(
                        donor_lookup[(fold.unit_id, donor, family, variant)]["budget_auc"]
                    )
                    donor_differences.append(full - other)
            donor_summary = diagnostic.paired_summary(
                donor_differences,
                replicates=int(config["sign_flip_replicates"]),
                seed=int(config["sign_flip_seed"]) + variant_index * 10 + family_index,
            )
            fold_values = (
                rare_fold_differences if family == "primary_rare" else common_fold_differences
            )
            row = {
                "comparator_variant": variant,
                "label_family": family,
                "fold_endpoint": (
                    "macro_primary_rare_recall_auc"
                    if family == "primary_rare"
                    else "macro_common_recall_auc"
                ),
                "mean_fold_difference": float(np.mean(fold_values)),
                "minimum_fold_difference": min(fold_values),
                "maximum_fold_difference": max(fold_values),
                "fold_sign_p_value": exact_fold_sign_p(fold_values),
                **donor_summary,
                "holm_sign_flip_p_value": "PENDING" if family == "primary_rare" else "",
            }
            contrast_rows.append(row)
            if family == "primary_rare":
                raw_donor_p[variant] = float(donor_summary["sign_flip_p_value_two_sided"])
    adjusted = holm_adjust(raw_donor_p)
    for row in contrast_rows:
        if row["label_family"] == "primary_rare":
            row["holm_sign_flip_p_value"] = adjusted[str(row["comparator_variant"])]

    removal_variants = {
        "donor": "FacilityGlobal",
        "global": "FacilityDonor",
        "facility": "GlobalDonor",
    }
    component_rows = []
    for component, variant in removal_variants.items():
        rare = next(
            row
            for row in contrast_rows
            if row["comparator_variant"] == variant
            and row["label_family"] == "primary_rare"
        )
        common = next(
            row
            for row in contrast_rows
            if row["comparator_variant"] == variant and row["label_family"] == "common"
        )
        component_rows.append(
            {
                "removed_component": component,
                "ablation_variant": variant,
                "full_minus_ablation_fold_rare_auc": rare["mean_fold_difference"],
                "full_minus_ablation_donor_rare_auc": rare["mean_paired_difference"],
                "donor_rare_ci_low": rare["confidence_interval_low"],
                "donor_rare_ci_high": rare["confidence_interval_high"],
                "donor_rare_sign_flip_p": rare["sign_flip_p_value_two_sided"],
                "full_minus_ablation_fold_common_auc": common["mean_fold_difference"],
                "full_minus_ablation_donor_common_auc": common["mean_paired_difference"],
            }
        )

    checks = {
        "full_objective_reproduces_all_four_frozen_scrive_queues": True,
        "all_submodular_certificates_pass": all(
            row["all_groups_emitted_once"] is True
            and row["objective_monotone"] is True
            and row["greedy_marginals_nonincreasing"] is True
            for row in build_rows
            if row["variant"] in WEIGHT_VARIANTS
        ),
        "all_component_removals_reduce_donor_rare_auc": all(
            float(row["full_minus_ablation_donor_rare_auc"]) > 0.0
            for row in component_rows
        ),
        "all_component_removal_rare_intervals_exclude_zero": all(
            float(row["donor_rare_ci_low"]) > 0.0 for row in component_rows
        ),
    }
    decision = (
        "FULL_OBJECTIVE_COMPONENTS_SUPPORTED_ON_REAL_DATA_POST_HOC"
        if all(checks.values())
        else "PARTIAL_OR_NO_REAL_DATA_SUPPORT_FOR_FULL_OBJECTIVE"
    )
    STAGE.mkdir(parents=True, exist_ok=False)
    tables = {
        "queue_build_audit.tsv.gz": build_rows,
        "fold_ablation_metrics.tsv.gz": fold_rows,
        "ablation_budget_curves.tsv.gz": curve_rows,
        "donor_ablation_metrics.tsv.gz": donor_rows,
        "ablation_contrasts.tsv.gz": contrast_rows,
        "component_contributions.tsv.gz": component_rows,
    }
    for name, rows in tables.items():
        base.write_tsv_gz(STAGE / name, rows, list(rows[0]))
    base.write_json(STAGE / "integrity_checks.json", checks)
    report_lines = [
        "# P50 real-data ablation report",
        "",
        "All queues were built from the frozen P43 group posterior, group size, donor ID, and group ID only. Outcome labels were used only after every queue had been constructed.",
        "",
        f"Decision: `{decision}`",
        "",
        "## Component removal",
        "",
    ]
    for row in component_rows:
        report_lines.append(
            f"- Remove {row['removed_component']}: full-minus-ablation donor rare AUC "
            f"{float(row['full_minus_ablation_donor_rare_auc']):.6f} "
            f"(95% interval {float(row['donor_rare_ci_low']):.6f} to "
            f"{float(row['donor_rare_ci_high']):.6f})."
        )
    report_lines.extend(
        [
            "",
            "These are post hoc component diagnostics. They do not change the failed confirmatory status of the four-fold registered endpoint and must not be described as preregistered evidence.",
            "",
        ]
    )
    (STAGE / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "analysis_status": config["analysis_status"],
        "public_method_name": "scRIVE",
        "outcomes_used_for_queue_construction": False,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "config_sha256": base.sha256(CONFIG_PATH),
        "p43_plan_receipt_sha256": base.sha256(
            base.P43_ROOT / "artifacts" / "label_free_selector_execution_v1" / "receipt.json"
        ),
    }
    receipt["artifact_hashes"] = {
        path.relative_to(STAGE).as_posix(): base.sha256(path)
        for path in sorted(STAGE.rglob("*"))
        if path.is_file()
    }
    base.write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(
        json.dumps(
            {
                "decision": decision,
                "component_contributions": component_rows,
                "runtime_seconds": receipt["runtime_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
