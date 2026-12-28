"""Diagnose donor sensitivity without changing any frozen P43 queue."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT / "src", ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import run_postaudit_inference_v1 as base  # noqa: E402
from scrive.evaluation import GroupOutcome  # noqa: E402
from scrive.partition import ReviewAction  # noqa: E402
from scrive_p50.inference import (  # noqa: E402
    pseudo_observations,
    summarize_pseudo_observations,
)


OUTPUT = ROOT / "artifacts" / "postaudit_donor_diagnostics_v1"
STAGE = ROOT / "artifacts" / ".postaudit_donor_diagnostics_v1.staging"
PRIMARY_COMPARATORS = ("FacilityLocation", "CoreSetKCenter")


def resolved(outcome: GroupOutcome, label: str) -> bool:
    counts = dict(outcome.label_counts)
    count = int(counts.get(label, 0))
    return count >= 5 and outcome.total_cells > 0 and count / outcome.total_cells >= 0.5


def normalized_auc(budgets: Sequence[float], values: Sequence[float]) -> float:
    x = np.asarray((0.0, *map(float, budgets)), dtype=np.float64)
    y = np.asarray((0.0, *map(float, values)), dtype=np.float64)
    return float(np.trapezoid(y, x=x) / x[-1])


def donor_label_set(
    fold: base.FoldData, donor: str, labels: Sequence[str]
) -> tuple[str, ...]:
    outcomes = {
        outcome.group_id: outcome
        for outcome in fold.outcomes
        if fold.group_to_donor[outcome.group_id] == donor
    }
    return tuple(
        label
        for label in labels
        if any(resolved(outcome, label) for outcome in outcomes.values())
    )


def plan_donor_metrics(
    actions: Sequence[ReviewAction],
    fold: base.FoldData,
    donor: str,
    labels: Sequence[str],
    budgets: Sequence[float],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    outcome_by_group = {outcome.group_id: outcome for outcome in fold.outcomes}
    resolvable = donor_label_set(fold, donor, labels)
    if not resolvable:
        return (
            {
                "resolvable_label_count": 0.0,
                "budget_auc": float("nan"),
                "full_rank_score": float("nan"),
                "recall_at_20pct": float("nan"),
            },
            [],
        )
    first_rank: dict[str, int | None] = {label: None for label in resolvable}
    for rank, action in enumerate(actions, start=1):
        group_id = action.group_ids[0]
        if fold.group_to_donor[group_id] != donor:
            continue
        outcome = outcome_by_group[group_id]
        for label in resolvable:
            if first_rank[label] is None and resolved(outcome, label):
                first_rank[label] = rank
    if any(value is None for value in first_rank.values()):
        raise RuntimeError("complete queue failed to recover a donor-resolvable label")
    action_count = len(actions)
    budget_actions = [max(1, math.ceil(value * action_count)) for value in budgets]
    recalls = [
        np.mean([int(first_rank[label] <= limit) for label in resolvable])
        for limit in budget_actions
    ]
    label_rows = [
        {
            "unit_id": fold.unit_id,
            "donor_id": donor,
            "label": label,
            "first_action_rank": int(first_rank[label]),
            "normalized_first_action_rank": float(first_rank[label] / action_count),
            "rank_score": float(1.0 - first_rank[label] / action_count),
        }
        for label in resolvable
    ]
    return (
        {
            "resolvable_label_count": float(len(resolvable)),
            "budget_auc": normalized_auc(budgets, recalls),
            "full_rank_score": float(
                np.mean([1.0 - first_rank[label] / action_count for label in resolvable])
            ),
            "recall_at_20pct": float(recalls[budgets.index(0.2)]),
        },
        label_rows,
    )


def method_donor_metrics(
    method_id: str,
    fold: base.FoldData,
    donor: str,
    labels: Sequence[str],
    budgets: Sequence[float],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    if method_id != "RandomSingleton_mean100":
        return plan_donor_metrics(
            fold.plans[method_id], fold, donor, labels, budgets
        )
    metrics = []
    for random_id in fold.random_plan_ids:
        current, _ = plan_donor_metrics(
            fold.plans[random_id], fold, donor, labels, budgets
        )
        metrics.append(current)
    return (
        {
            key: float(np.nanmean([row[key] for row in metrics]))
            for key in metrics[0]
        },
        [],
    )


def sign_flip_p(
    values: np.ndarray, *, replicates: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    observed = float(np.mean(values))
    absolute = abs(observed)
    two = 0
    greater = 0
    completed = 0
    while completed < replicates:
        current = min(20000, replicates - completed)
        signs = rng.integers(0, 2, size=(current, len(values)), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = signs @ values / len(values)
        two += int(np.count_nonzero(np.abs(permuted) >= absolute - 1e-15))
        greater += int(np.count_nonzero(permuted >= observed - 1e-15))
        completed += current
    return (two + 1) / (replicates + 1), (greater + 1) / (replicates + 1)


def paired_summary(
    values: Sequence[float], *, replicates: int, seed: int
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) < 3:
        raise RuntimeError("fewer than three evaluable donor contrasts")
    estimate = float(np.mean(array))
    se = float(np.std(array, ddof=1) / np.sqrt(len(array)))
    critical = float(stats.t.ppf(0.975, len(array) - 1))
    p_two, p_greater = sign_flip_p(array, replicates=replicates, seed=seed)
    return {
        "evaluable_donor_count": len(array),
        "mean_paired_difference": estimate,
        "standard_error": se,
        "confidence_interval_low": estimate - critical * se,
        "confidence_interval_high": estimate + critical * se,
        "t_p_value_two_sided": float(stats.ttest_1samp(array, 0.0).pvalue),
        "sign_flip_p_value_two_sided": p_two,
        "sign_flip_p_value_greater": p_greater,
        "positive_donor_fraction": float(np.mean(array > 0.0)),
        "nonnegative_donor_fraction": float(np.mean(array >= 0.0)),
        "minimum_donor_difference": float(np.min(array)),
        "maximum_donor_difference": float(np.max(array)),
    }


def fixed_budget_diagnostics(
    folds: Sequence[base.FoldData],
    budgets: Sequence[float],
    config: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    deletion_rows: list[dict[str, object]] = []
    inference_rows: list[dict[str, object]] = []
    endpoints = tuple(map(str, config["endpoints"]))
    sign_config = config["sign_flip"]
    for comparator_index, comparator in enumerate(PRIMARY_COMPARATORS):
        for endpoint_index, endpoint in enumerate(endpoints):
            all_pseudo: list[float] = []
            full_differences: list[float] = []
            for fold in folds:
                original_count = len(fold.plans["DirectFine"])
                full_scrive = base.method_endpoints(
                    "scRIVE",
                    fold.plans,
                    fold.outcomes,
                    fold,
                    original_count,
                    budgets,
                )[endpoint]
                full_comparator = base.method_endpoints(
                    comparator,
                    fold.plans,
                    fold.outcomes,
                    fold,
                    original_count,
                    budgets,
                )[endpoint]
                full_difference = full_scrive - full_comparator
                full_differences.append(full_difference)
                loo: list[float] = []
                for donor in fold.donors:
                    outcomes, plans = base.delete_donor(fold, donor)
                    scrive = base.method_endpoints(
                        "scRIVE",
                        plans,
                        outcomes,
                        fold,
                        original_count,
                        budgets,
                    )[endpoint]
                    other = base.method_endpoints(
                        comparator,
                        plans,
                        outcomes,
                        fold,
                        original_count,
                        budgets,
                    )[endpoint]
                    difference = scrive - other
                    loo.append(difference)
                    deletion_rows.append(
                        {
                            "unit_id": fold.unit_id,
                            "deleted_donor": donor,
                            "comparator": comparator,
                            "endpoint": endpoint,
                            "original_budget_denominator": original_count,
                            "retained_action_count": len(plans["DirectFine"]),
                            "full_difference": full_difference,
                            "leave_one_donor_difference": difference,
                        }
                    )
                all_pseudo.extend(
                    map(float, pseudo_observations(full_difference, loo))
                )
            summary = summarize_pseudo_observations(
                float(np.mean(full_differences)),
                all_pseudo,
                confidence_level=float(config["confidence_level"]),
                sign_flip_replicates=int(sign_config["replicates"]),
                sign_flip_seed=(
                    int(sign_config["seed"])
                    + 1000
                    + comparator_index * 100
                    + endpoint_index
                ),
            )
            inference_rows.append(
                {
                    "comparator": comparator,
                    "endpoint": endpoint,
                    **asdict(summary),
                }
            )
    return deletion_rows, inference_rows


def main() -> None:
    started = time.perf_counter()
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("P50 diagnostic output exists; refusing to overwrite")
    config = base.read_json(base.CONFIG_PATH)
    p43_config = base.read_json(base.P43_CONFIG)
    budgets = tuple(map(float, config["budget_fractions"]))
    methods = tuple(map(str, config["methods"]))
    folds = [base.load_fold(unit, p43_config) for unit in config["execution_units"]]
    metric_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    for fold in folds:
        for donor in fold.donors:
            for label_family, labels in (
                ("primary_rare", fold.eligibility.primary_rare_labels),
                ("common", fold.eligibility.common_labels),
            ):
                for method_id in methods:
                    metrics, first_ranks = method_donor_metrics(
                        method_id, fold, donor, labels, budgets
                    )
                    metric_rows.append(
                        {
                            "unit_id": fold.unit_id,
                            "donor_id": donor,
                            "label_family": label_family,
                            "method_id": method_id,
                            **metrics,
                        }
                    )
                    for row in first_ranks:
                        label_rows.append(
                            {
                                **row,
                                "label_family": label_family,
                                "method_id": method_id,
                            }
                        )

    lookup = {
        (row["unit_id"], row["donor_id"], row["label_family"], row["method_id"]): row
        for row in metric_rows
    }
    contrast_rows: list[dict[str, object]] = []
    inference_rows: list[dict[str, object]] = []
    metric_ids = ("budget_auc", "full_rank_score", "recall_at_20pct")
    sign_config = config["sign_flip"]
    for comparator_index, comparator in enumerate(
        method for method in methods if method != "scRIVE"
    ):
        for family_index, label_family in enumerate(("primary_rare", "common")):
            for metric_index, metric_id in enumerate(metric_ids):
                differences: list[float] = []
                for fold in folds:
                    for donor in fold.donors:
                        scrive = float(
                            lookup[
                                (fold.unit_id, donor, label_family, "scRIVE")
                            ][metric_id]
                        )
                        other = float(
                            lookup[
                                (fold.unit_id, donor, label_family, comparator)
                            ][metric_id]
                        )
                        difference = scrive - other
                        differences.append(difference)
                        contrast_rows.append(
                            {
                                "unit_id": fold.unit_id,
                                "donor_id": donor,
                                "label_family": label_family,
                                "metric_id": metric_id,
                                "comparator": comparator,
                                "scRIVE": scrive,
                                "comparator_value": other,
                                "difference": difference,
                            }
                        )
                summary = paired_summary(
                    differences,
                    replicates=int(sign_config["replicates"]),
                    seed=(
                        int(sign_config["seed"])
                        + 2000
                        + comparator_index * 100
                        + family_index * 10
                        + metric_index
                    ),
                )
                inference_rows.append(
                    {
                        "label_family": label_family,
                        "metric_id": metric_id,
                        "comparator": comparator,
                        **summary,
                    }
                )

    fixed_rows, fixed_inference = fixed_budget_diagnostics(
        folds, budgets, config
    )
    primary_rare = next(
        row
        for row in inference_rows
        if row["label_family"] == "primary_rare"
        and row["metric_id"] == "budget_auc"
        and row["comparator"] == "FacilityLocation"
    )
    primary_common = next(
        row
        for row in inference_rows
        if row["label_family"] == "common"
        and row["metric_id"] == "budget_auc"
        and row["comparator"] == "FacilityLocation"
    )
    checks = {
        "all_28_donors_have_evaluable_primary_rare_actions": int(
            primary_rare["evaluable_donor_count"]
        )
        == 28,
        "donor_specific_rare_auc_mean_positive": float(
            primary_rare["mean_paired_difference"]
        )
        > 0.0,
        "donor_specific_rare_auc_interval_excludes_zero": float(
            primary_rare["confidence_interval_low"]
        )
        > 0.0,
        "donor_specific_common_auc_interval_includes_zero": float(
            primary_common["confidence_interval_low"]
        )
        <= 0.0
        <= float(primary_common["confidence_interval_high"]),
    }
    decision = (
        "DONOR_RANKING_MECHANISM_SUPPORTED_POST_HOC"
        if all(checks.values())
        else "DONOR_RANKING_MECHANISM_NOT_ROBUST"
    )
    STAGE.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "donor_endpoint_metrics.tsv.gz": metric_rows,
        "donor_endpoint_contrasts.tsv.gz": contrast_rows,
        "donor_endpoint_inference.tsv.gz": inference_rows,
        "donor_label_first_resolution.tsv.gz": label_rows,
        "fixed_budget_delete_one.tsv.gz": fixed_rows,
        "fixed_budget_delete_one_inference.tsv.gz": fixed_inference,
    }.items():
        base.write_tsv_gz(STAGE / name, rows, list(rows[0]))
    base.write_json(STAGE / "integrity_checks.json", checks)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "analysis_status": "post_hoc_mechanism_diagnostic",
        "changes_to_frozen_queues": False,
        "public_method_name": "scRIVE",
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "source_p50_inference_receipt_sha256": base.sha256(
            ROOT / "artifacts" / "postaudit_inference_v1" / "receipt.json"
        ),
    }
    report = f"""# P50 donor endpoint diagnostic

The original full-fold endpoint remains the primary descriptive endpoint. This
post hoc diagnostic asks a narrower mechanistic question: among labels that
have at least one resolving action in a given donor, does the frozen global
queue place those actions earlier?

For primary rare labels, the donor-specific budget-AUC difference between
scRIVE and FacilityLocation was
{float(primary_rare['mean_paired_difference']):.6f} (95% t interval
{float(primary_rare['confidence_interval_low']):.6f} to
{float(primary_rare['confidence_interval_high']):.6f}; sign-flip
P={float(primary_rare['sign_flip_p_value_two_sided']):.6g}). For common labels,
the corresponding difference was
{float(primary_common['mean_paired_difference']):.6f} (95% interval
{float(primary_common['confidence_interval_low']):.6f} to
{float(primary_common['confidence_interval_high']):.6f}).

This diagnostic cannot replace the failed delete-one-donor inference for the
registered fold-level endpoint. Its role is to distinguish unstable aggregate
thresholding from a failure of the queue-ranking mechanism.

Decision: `{decision}`
"""
    (STAGE / "REPORT.md").write_text(report, encoding="utf-8")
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
                "rare_vs_facility": primary_rare,
                "common_vs_facility": primary_common,
                "runtime_seconds": receipt["runtime_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
