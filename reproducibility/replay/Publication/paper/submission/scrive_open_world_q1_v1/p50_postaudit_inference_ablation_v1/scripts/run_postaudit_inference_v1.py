"""Run donor-delete-one inference on the frozen P43 oral validation queues."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P39_ROOT = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P43_ROOT = Q1_ROOT / "p43_fresh_external_validation_oral_v1"
for candidate in (ROOT / "src", P39_ROOT, P39_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from pipeline.outcome_evaluation_v1 import build_group_outcomes  # noqa: E402
from scrive.evaluation import (  # noqa: E402
    GroupOutcome,
    LabelEligibility,
    QueueOutcomeMetrics,
    classify_query_labels,
    evaluate_action_queue,
)
from scrive.partition import ReviewAction  # noqa: E402
from scrive_p50.inference import (  # noqa: E402
    holm_adjust,
    pseudo_observations,
    summarize_pseudo_observations,
)


CONFIG_PATH = ROOT / "config" / "postaudit_inference_registry_v1.json"
P43_CONFIG = P43_ROOT / "config" / "outcome_evaluation_registry_v1.json"
P43_PLAN_ROOT = P43_ROOT / "data" / "selector_plans_v1"
P43_PRIVATE_ROOT = P43_ROOT / "data" / "private_outcomes_v3"
P43_RESULTS = P43_ROOT / "artifacts" / "sealed_outcome_evaluation_v1"
OUTPUT = ROOT / "artifacts" / "postaudit_inference_v1"
STAGE = ROOT / "artifacts" / ".postaudit_inference_v1.staging"


@dataclass(frozen=True)
class FoldData:
    unit_id: str
    donors: tuple[str, ...]
    eligibility: LabelEligibility
    outcomes: tuple[GroupOutcome, ...]
    group_to_donor: Mapping[str, str]
    plans: Mapping[str, tuple[ReviewAction, ...]]
    random_plan_ids: tuple[str, ...]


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
    rows: Iterable[Mapping[str, object]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(
                    text,
                    fieldnames=list(fieldnames),
                    delimiter="\t",
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(rows)


def parse_bool(value: str) -> bool:
    normalized = str(value).strip().casefold()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def optional_float(value: str) -> float | None:
    return None if value == "" else float(value)


def read_actions(path: Path) -> tuple[ReviewAction, ...]:
    actions = tuple(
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
    if any(len(action.group_ids) != 1 for action in actions):
        raise RuntimeError(f"P50 requires singleton actions: {path}")
    emitted = [action.group_ids[0] for action in actions]
    if len(emitted) != len(set(emitted)):
        raise RuntimeError(f"action plan contains duplicate groups: {path}")
    return actions


def classify_population(
    population: Sequence[Mapping[str, str]], p43_config: Mapping[str, Any]
) -> LabelEligibility:
    thresholds = p43_config["rare_state_thresholds"]
    return classify_query_labels(
        [str(row[p43_config["label_source"]]) for row in population],
        [str(row["donor_id"]) for row in population],
        technical_labels=p43_config["technical_label_policy"]["excluded_exact_values"],
        primary_minimum_prevalence=float(thresholds["primary_minimum_prevalence"]),
        primary_maximum_prevalence=float(thresholds["primary_maximum_prevalence"]),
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


def load_fold(unit_id: str, p43_config: Mapping[str, Any]) -> FoldData:
    plan_root = P43_PLAN_ROOT / unit_id
    private_root = P43_PRIVATE_ROOT / unit_id
    population = read_tsv_gz(private_root / "query_population_outcomes.tsv.gz")
    selected = [row for row in population if row["selected_for_evaluation"] == "1"]
    membership = read_tsv_gz(plan_root / "query_group_membership.tsv.gz")
    group_rows = read_tsv_gz(plan_root / "group_evidence.tsv.gz")
    eligibility = classify_population(population, p43_config)
    outcomes = build_group_outcomes(
        membership,
        selected,
        label_field=str(p43_config["label_source"]),
    )
    group_to_donor = {row["group_id"]: row["donor_id"] for row in group_rows}
    if set(group_to_donor) != {outcome.group_id for outcome in outcomes}:
        raise RuntimeError(f"group and outcome identifiers differ: {unit_id}")
    manifest = read_json(plan_root / "unit_manifest.json")
    plans: dict[str, tuple[ReviewAction, ...]] = {}
    for summary in manifest["plans"]:
        plan_id = str(summary["plan_id"])
        path = plan_root / str(summary["actions_relative_path"])
        if sha256(path) != summary["actions_sha256"]:
            raise RuntimeError(f"P43 plan hash changed: {unit_id}/{plan_id}")
        plans[plan_id] = read_actions(path)
    random_ids = tuple(
        sorted(
            (key for key in plans if key.startswith("RandomSingleton__seed_")),
            key=lambda value: int(value.rsplit("_", 1)[1]),
        )
    )
    return FoldData(
        unit_id=unit_id,
        donors=tuple(sorted({row["donor_id"] for row in population})),
        eligibility=eligibility,
        outcomes=outcomes,
        group_to_donor=group_to_donor,
        plans=plans,
        random_plan_ids=random_ids,
    )


def delete_donor(
    fold: FoldData, donor: str
) -> tuple[tuple[GroupOutcome, ...], dict[str, tuple[ReviewAction, ...]]]:
    removed = {
        group_id
        for group_id, group_donor in fold.group_to_donor.items()
        if group_donor == donor
    }
    if not removed:
        raise RuntimeError(f"donor has no groups: {fold.unit_id}/{donor}")
    outcomes = tuple(
        outcome for outcome in fold.outcomes if outcome.group_id not in removed
    )
    expected = {outcome.group_id for outcome in outcomes}
    plans: dict[str, tuple[ReviewAction, ...]] = {}
    for method_id, actions in fold.plans.items():
        retained = [
            action for action in actions if action.group_ids[0] not in removed
        ]
        plans[method_id] = tuple(
            replace(action, action_rank=rank)
            for rank, action in enumerate(retained, start=1)
        )
        emitted = [action.group_ids[0] for action in plans[method_id]]
        if len(emitted) != len(set(emitted)) or set(emitted) != expected:
            raise RuntimeError(
                f"delete-one queue does not cover remaining groups once: "
                f"{fold.unit_id}/{donor}/{method_id}"
            )
    return outcomes, plans


def evaluate_plan(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    fold: FoldData,
    directfine_action_count: int,
    budgets: Sequence[float],
) -> QueueOutcomeMetrics:
    return evaluate_action_queue(
        actions,
        outcomes,
        primary_rare_labels=fold.eligibility.primary_rare_labels,
        common_labels=fold.eligibility.common_labels,
        directfine_action_count=directfine_action_count,
        budget_fractions=budgets,
    )


def method_endpoints(
    method_id: str,
    plans: Mapping[str, tuple[ReviewAction, ...]],
    outcomes: Sequence[GroupOutcome],
    fold: FoldData,
    directfine_action_count: int,
    budgets: Sequence[float],
) -> dict[str, float]:
    if method_id == "RandomSingleton_mean100":
        metrics = [
            evaluate_plan(
                plans[random_id], outcomes, fold, directfine_action_count, budgets
            )
            for random_id in fold.random_plan_ids
        ]
        return {
            "macro_primary_rare_recall_auc": float(
                np.mean([item.macro_primary_rare_recall_auc for item in metrics])
            ),
            "macro_common_recall_auc": float(
                np.mean([item.macro_common_recall_auc for item in metrics])
            ),
        }
    metric = evaluate_plan(
        plans[method_id], outcomes, fold, directfine_action_count, budgets
    )
    return {
        "macro_primary_rare_recall_auc": float(
            metric.macro_primary_rare_recall_auc
        ),
        "macro_common_recall_auc": float(metric.macro_common_recall_auc),
    }


def verify_historical_points(
    fold_rows: Sequence[Mapping[str, object]], *, tolerance: float = 1e-12
) -> None:
    historical = {
        (row["unit_id"], row["method_id"]): row
        for row in read_tsv_gz(P43_RESULTS / "method_metrics.tsv.gz")
    }
    for row in fold_rows:
        key = (str(row["unit_id"]), str(row["method_id"]))
        reference = historical[key]
        for endpoint in (
            "macro_primary_rare_recall_auc",
            "macro_common_recall_auc",
        ):
            if not math.isclose(
                float(row[endpoint]),
                float(reference[endpoint]),
                rel_tol=0.0,
                abs_tol=tolerance,
            ):
                raise RuntimeError(f"P50 point estimate does not reproduce P43: {key}")


def exact_fold_sign_p(values: Sequence[float]) -> float:
    nonzero = [float(value) for value in values if float(value) != 0.0]
    if not nonzero:
        return 1.0
    positives = sum(value > 0.0 for value in nonzero)
    return float(stats.binomtest(positives, len(nonzero), 0.5).pvalue)


def build_report(
    primary_rows: Sequence[Mapping[str, object]],
    receipt: Mapping[str, object],
) -> str:
    rare = next(
        row
        for row in primary_rows
        if row["endpoint"] == "macro_primary_rare_recall_auc"
    )
    common = next(
        row
        for row in primary_rows
        if row["endpoint"] == "macro_common_recall_auc"
    )
    return f"""# P50 post-audit donor inference report

## Scope

This is a post hoc conditional reanalysis of the frozen P43 oral external
validation. It does not rerun or tune the representation, grouping, label
eligibility, scRIVE queue, comparator queues, or resolution rule. Each
leave-one-donor replicate removes that donor's groups and review actions; it
never duplicates a donor or action.

## Primary comparison

For scRIVE minus FacilityLocation, the full-sample equal-fold rare-state AUC
difference was {float(rare['full_sample_estimate']):.6f}. The 28-donor
jackknife bias-corrected estimate was
{float(rare['jackknife_bias_corrected_estimate']):.6f} (95% t interval
{float(rare['confidence_interval_low']):.6f} to
{float(rare['confidence_interval_high']):.6f}; null-centered sign-flip
P={float(rare['sign_flip_p_value_two_sided']):.6g}). The exact two-sided sign
test across the four frozen folds was P={float(rare['fold_sign_p_value']):.6g}.

The common-state AUC difference was
{float(common['full_sample_estimate']):.6f}; its jackknife interval was
{float(common['confidence_interval_low']):.6f} to
{float(common['confidence_interval_high']):.6f}. The one-sided 95% lower bound
was {float(common['one_sided_95_lower_bound']):.6f}, compared with the
pre-existing -0.02 sensitivity margin.

## Interpretation boundary

These results support or weaken robustness only under the already frozen P43
pipeline. They are not a preregistered confirmatory analysis, and they do not
propagate uncertainty from representation learning, semantic grouping, or
label eligibility. The legacy donor-multiplicity bootstrap P values must not be
used as null tests.

## Decision

`{receipt['decision']}`
"""


def main() -> None:
    started = time.perf_counter()
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("P50 inference output exists; refusing to overwrite")
    config = read_json(CONFIG_PATH)
    p43_config = read_json(P43_CONFIG)
    p43_receipt = read_json(P43_RESULTS / "receipt.json")
    if p43_receipt.get("decision") != "GO_C19_FRESH_EXTERNAL_CONFIRMATION_GATE_MET":
        raise RuntimeError("P43 frozen outcome artifact is incomplete")
    units = tuple(map(str, config["execution_units"]))
    methods = tuple(map(str, config["methods"]))
    budgets = tuple(map(float, config["budget_fractions"]))
    folds = [load_fold(unit_id, p43_config) for unit_id in units]
    if any(len(fold.donors) != int(config["query_donor_count_per_fold"]) for fold in folds):
        raise RuntimeError("query donor count differs from the P50 registry")
    if any(
        len(fold.random_plan_ids) != int(config["random_singleton_seed_count"])
        for fold in folds
    ):
        raise RuntimeError("RandomSingleton plan count differs from the P50 registry")

    fold_points: list[dict[str, object]] = []
    leave_one_rows: list[dict[str, object]] = []
    full_lookup: dict[tuple[str, str, str], float] = {}
    loo_lookup: dict[tuple[str, str, str, str], float] = {}
    for fold in folds:
        directfine_count = len(fold.plans["DirectFine"])
        for method_id in methods:
            values = method_endpoints(
                method_id,
                fold.plans,
                fold.outcomes,
                fold,
                directfine_count,
                budgets,
            )
            row = {"unit_id": fold.unit_id, "method_id": method_id, **values}
            fold_points.append(row)
            for endpoint, value in values.items():
                full_lookup[(fold.unit_id, method_id, endpoint)] = float(value)
        for donor in fold.donors:
            outcomes, plans = delete_donor(fold, donor)
            retained_count = len(plans["DirectFine"])
            for method_id in methods:
                values = method_endpoints(
                    method_id,
                    plans,
                    outcomes,
                    fold,
                    retained_count,
                    budgets,
                )
                leave_one_rows.append(
                    {
                        "unit_id": fold.unit_id,
                        "deleted_donor": donor,
                        "method_id": method_id,
                        "retained_actions": retained_count,
                        **values,
                    }
                )
                for endpoint, value in values.items():
                    loo_lookup[(fold.unit_id, donor, method_id, endpoint)] = float(
                        value
                    )
    verify_historical_points(fold_points)

    comparator_ids = tuple(method for method in methods if method != "scRIVE")
    endpoint_ids = tuple(map(str, config["endpoints"]))
    pseudo_rows: list[dict[str, object]] = []
    inference_rows: list[dict[str, object]] = []
    fold_contrast_rows: list[dict[str, object]] = []
    leave_fold_rows: list[dict[str, object]] = []
    sign_flip = config["sign_flip"]
    confidence = float(config["confidence_level"])
    margin = float(config["common_state_noninferiority_margin"])
    raw_rare_p: dict[str, float] = {}

    for comparator_index, comparator in enumerate(comparator_ids):
        for endpoint_index, endpoint in enumerate(endpoint_ids):
            fold_differences: list[float] = []
            all_pseudo: list[float] = []
            for fold in folds:
                full_difference = (
                    full_lookup[(fold.unit_id, "scRIVE", endpoint)]
                    - full_lookup[(fold.unit_id, comparator, endpoint)]
                )
                fold_differences.append(full_difference)
                loo_differences = np.asarray(
                    [
                        loo_lookup[(fold.unit_id, donor, "scRIVE", endpoint)]
                        - loo_lookup[(fold.unit_id, donor, comparator, endpoint)]
                        for donor in fold.donors
                    ],
                    dtype=np.float64,
                )
                fold_pseudo = pseudo_observations(
                    full_difference, loo_differences
                )
                all_pseudo.extend(map(float, fold_pseudo))
                for donor, loo_difference, pseudo_value in zip(
                    fold.donors, loo_differences, fold_pseudo, strict=True
                ):
                    pseudo_rows.append(
                        {
                            "unit_id": fold.unit_id,
                            "donor_id": donor,
                            "comparator": comparator,
                            "endpoint": endpoint,
                            "full_fold_difference": full_difference,
                            "leave_one_donor_difference": float(loo_difference),
                            "pseudo_observation": float(pseudo_value),
                        }
                    )
                fold_contrast_rows.append(
                    {
                        "unit_id": fold.unit_id,
                        "comparator": comparator,
                        "endpoint": endpoint,
                        "difference": full_difference,
                    }
                )
            full_aggregate = float(np.mean(fold_differences))
            seed = int(sign_flip["seed"]) + 100 * comparator_index + endpoint_index
            summary = summarize_pseudo_observations(
                full_aggregate,
                all_pseudo,
                confidence_level=confidence,
                sign_flip_replicates=int(sign_flip["replicates"]),
                sign_flip_seed=seed,
            )
            pseudo_values = np.asarray(all_pseudo, dtype=np.float64)
            one_sided_critical = float(
                stats.t.ppf(confidence, summary.degrees_of_freedom)
            )
            one_sided_lower = (
                summary.jackknife_bias_corrected_estimate
                - one_sided_critical * summary.standard_error
            )
            ni_summary = summarize_pseudo_observations(
                full_aggregate - margin,
                pseudo_values - margin,
                confidence_level=confidence,
                sign_flip_replicates=int(sign_flip["replicates"]),
                sign_flip_seed=seed + 50000,
            )
            row = {
                "comparator": comparator,
                "endpoint": endpoint,
                **asdict(summary),
                "fold_sign_p_value": exact_fold_sign_p(fold_differences),
                "minimum_fold_difference": min(fold_differences),
                "maximum_fold_difference": max(fold_differences),
                "one_sided_95_lower_bound": one_sided_lower,
                "noninferiority_margin": margin if "common" in endpoint else "",
                "noninferiority_sign_flip_p_value": (
                    ni_summary.sign_flip_p_value_greater
                    if "common" in endpoint
                    else ""
                ),
                "rare_holm_sign_flip_p_value": "PENDING" if "rare" in endpoint else "",
            }
            inference_rows.append(row)
            if "rare" in endpoint:
                raw_rare_p[comparator] = summary.sign_flip_p_value_two_sided
            for omitted in folds:
                retained = [
                    value
                    for fold, value in zip(folds, fold_differences, strict=True)
                    if fold.unit_id != omitted.unit_id
                ]
                leave_fold_rows.append(
                    {
                        "omitted_unit_id": omitted.unit_id,
                        "comparator": comparator,
                        "endpoint": endpoint,
                        "retained_fold_count": len(retained),
                        "mean_difference": float(np.mean(retained)),
                        "minimum_retained_fold_difference": min(retained),
                        "maximum_retained_fold_difference": max(retained),
                    }
                )

    adjusted = holm_adjust(raw_rare_p)
    for row in inference_rows:
        if "rare" in str(row["endpoint"]):
            row["rare_holm_sign_flip_p_value"] = adjusted[str(row["comparator"])]

    primary = [
        row
        for row in inference_rows
        if row["comparator"] == config["primary_comparator"]
    ]
    primary_rare = next(row for row in primary if "rare" in str(row["endpoint"]))
    primary_common = next(
        row for row in primary if "common" in str(row["endpoint"])
    )
    checks = {
        "all_28_delete_one_donor_replicates_completed": len(
            {
                (row["unit_id"], row["deleted_donor"])
                for row in leave_one_rows
            }
        )
        == 28,
        "full_point_estimates_reproduce_p43": True,
        "no_delete_one_queue_duplicates_or_omissions": True,
        "primary_rare_full_difference_positive": float(
            primary_rare["full_sample_estimate"]
        )
        > 0.0,
        "primary_rare_jackknife_interval_excludes_zero": float(
            primary_rare["confidence_interval_low"]
        )
        > 0.0,
        "primary_rare_null_centered_sign_flip_p_below_0_05": float(
            primary_rare["sign_flip_p_value_two_sided"]
        )
        < 0.05,
        "primary_rare_all_fold_differences_nonnegative": float(
            primary_rare["minimum_fold_difference"]
        )
        >= 0.0,
        "common_one_sided_lower_bound_above_sensitivity_margin": float(
            primary_common["one_sided_95_lower_bound"]
        )
        > margin,
    }
    decision = (
        "SUPPORTS_CONDITIONAL_DONOR_ROBUSTNESS_POST_AUDIT"
        if all(checks.values())
        else "STOP_CONDITIONAL_DONOR_ROBUSTNESS_NOT_ESTABLISHED"
    )

    STAGE.mkdir(parents=True, exist_ok=False)
    tables = {
        "fold_point_estimates.tsv.gz": fold_points,
        "leave_one_donor_estimates.tsv.gz": leave_one_rows,
        "donor_pseudovalues.tsv.gz": pseudo_rows,
        "fold_contrasts.tsv.gz": fold_contrast_rows,
        "contrast_inference.tsv.gz": inference_rows,
        "leave_one_fold_out.tsv.gz": leave_fold_rows,
    }
    for name, rows in tables.items():
        if not rows:
            raise RuntimeError(f"empty P50 output table: {name}")
        write_tsv_gz(STAGE / name, rows, list(rows[0]))

    input_paths = [
        CONFIG_PATH,
        P43_CONFIG,
        P43_RESULTS / "receipt.json",
        P43_RESULTS / "method_metrics.tsv.gz",
    ]
    for fold in folds:
        input_paths.extend(
            [
                P43_PLAN_ROOT / fold.unit_id / "unit_manifest.json",
                P43_PLAN_ROOT / fold.unit_id / "query_group_membership.tsv.gz",
                P43_PLAN_ROOT / fold.unit_id / "group_evidence.tsv.gz",
                P43_PRIVATE_ROOT
                / fold.unit_id
                / "query_population_outcomes.tsv.gz",
            ]
        )
        manifest = read_json(P43_PLAN_ROOT / fold.unit_id / "unit_manifest.json")
        input_paths.extend(
            P43_PLAN_ROOT / fold.unit_id / str(item["actions_relative_path"])
            for item in manifest["plans"]
        )
    input_hashes = {
        path.relative_to(Q1_ROOT).as_posix(): sha256(path)
        for path in sorted(set(input_paths))
    }
    write_json(STAGE / "input_hashes.json", input_hashes)
    write_json(STAGE / "integrity_checks.json", checks)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "analysis_status": config["analysis_status"],
        "conditional_on_frozen_upstream_pipeline": True,
        "legacy_bootstrap_p_values_valid_null_tests": False,
        "public_method_name": "scRIVE",
        "execution_units": list(units),
        "query_donor_count": sum(len(fold.donors) for fold in folds),
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "config_sha256": sha256(CONFIG_PATH),
        "p43_receipt_sha256": sha256(P43_RESULTS / "receipt.json"),
    }
    (STAGE / "REPORT.md").write_text(
        build_report(primary, receipt), encoding="utf-8"
    )
    receipt["artifact_hashes"] = {
        path.relative_to(STAGE).as_posix(): sha256(path)
        for path in sorted(STAGE.rglob("*"))
        if path.is_file()
    }
    write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(
        json.dumps(
            {
                "decision": decision,
                "primary_rare_difference": primary_rare["full_sample_estimate"],
                "primary_rare_ci": [
                    primary_rare["confidence_interval_low"],
                    primary_rare["confidence_interval_high"],
                ],
                "primary_rare_sign_flip_p": primary_rare[
                    "sign_flip_p_value_two_sided"
                ],
                "primary_common_one_sided_lower": primary_common[
                    "one_sided_95_lower_bound"
                ],
                "runtime_seconds": receipt["runtime_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
