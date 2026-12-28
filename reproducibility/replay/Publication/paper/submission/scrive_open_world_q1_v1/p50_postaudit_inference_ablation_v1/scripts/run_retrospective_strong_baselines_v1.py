"""Add strong outcome-blind queues to the four retrospective atlases."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P34_ROOT = Q1_ROOT / "p34_clean_empirical_rebuild_v1"
P41_SRC = Q1_ROOT / "p41_donor_robust_submodular_queue_v1" / "src"
for candidate in (ROOT / "src", ROOT / "scripts", P41_SRC):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import diagnose_donor_endpoints_v1 as diagnostic  # noqa: E402
import run_postaudit_inference_v1 as base  # noqa: E402
import run_realdata_ablation_v1 as ablation  # noqa: E402
from pipeline.outcome_evaluation_v1 import build_group_outcomes  # noqa: E402
from scrive.evaluation import classify_query_labels, evaluate_action_queue  # noqa: E402
from scrive_p41 import build_donor_robust_facility_order  # noqa: E402


PLAN_ROOT = P34_ROOT / "data" / "selector_plans_v3_1"
PRIVATE_ROOT = P34_ROOT / "data" / "private_outcomes_v3"
P34_CONFIG = P34_ROOT / "config" / "outcome_evaluation_registry_v1.json"
OUTPUT = ROOT / "artifacts" / "retrospective_strong_baselines_v1"
STAGE = ROOT / "artifacts" / ".retrospective_strong_baselines_v1.staging"
UNITS = ("C09", "C11", "C14", "C17_F1", "C17_F2", "C17_F3", "C17_F4")
DATASET_BY_UNIT = {
    "C09": "adult_kidney",
    "C11": "colorectal_cancer",
    "C14": "skeletal_muscle",
    "C17_F1": "adult_heart",
    "C17_F2": "adult_heart",
    "C17_F3": "adult_heart",
    "C17_F4": "adult_heart",
}
EXISTING_METHODS = (
    "FacilityLocation",
    "DirectFine",
    "EntropyQueue",
    "CoreSetKCenter",
)
NEW_METHODS = (
    "scRIVE",
    "FacilityDonor",
    "PredictedClassRoundRobin",
    "DonorClassRoundRobin",
)
COMMON_MARGIN = -0.02


def eligibility_for(
    population: Sequence[Mapping[str, str]], config: Mapping[str, Any]
):
    thresholds = config["rare_state_thresholds"]
    return classify_query_labels(
        [str(row[config["primary_label_source"]]) for row in population],
        [str(row["donor_id"]) for row in population],
        technical_labels=config["technical_label_policy"]["excluded_exact_values"],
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


def load_fold(unit_id: str, config: Mapping[str, Any]) -> base.FoldData:
    plan_root = PLAN_ROOT / unit_id
    private_root = PRIVATE_ROOT / unit_id
    population = base.read_tsv_gz(private_root / "query_population_outcomes.tsv.gz")
    selected = [row for row in population if row["selected_for_evaluation"] == "1"]
    membership = base.read_tsv_gz(plan_root / "query_group_membership.tsv.gz")
    groups = base.read_tsv_gz(plan_root / "group_evidence.tsv.gz")
    outcomes = build_group_outcomes(
        membership,
        selected,
        label_field=str(config["primary_label_source"]),
    )
    plans = {
        method: base.read_actions(plan_root / "plans" / f"{method}.actions.tsv.gz")
        for method in EXISTING_METHODS
    }
    return base.FoldData(
        unit_id=unit_id,
        donors=tuple(sorted({row["donor_id"] for row in population})),
        eligibility=eligibility_for(population, config),
        outcomes=outcomes,
        group_to_donor={row["group_id"]: row["donor_id"] for row in groups},
        plans=plans,
        random_plan_ids=(),
    )


def group_inputs(unit_id: str):
    root = PLAN_ROOT / unit_id
    rows = base.read_tsv_gz(root / "group_evidence.tsv.gz")
    probabilities = np.square(
        np.load(root / "group_sqrt_probabilities.npy").astype(np.float64)
    )
    sizes = np.asarray([float(row["group_size"]) for row in rows], dtype=np.float64)
    ids = tuple(row["group_id"] for row in rows)
    donors = tuple(row["donor_id"] for row in rows)
    if probabilities.shape[0] != len(rows):
        raise RuntimeError(f"retrospective group inputs differ: {unit_id}")
    return probabilities, sizes, ids, donors


def build_new_queues(fold: base.FoldData):
    probabilities, sizes, ids, donors = group_inputs(fold.unit_id)
    template = fold.plans["FacilityLocation"]
    queues = {}
    build_rows = []
    for method, weights in {
        "scRIVE": (0.5, 0.3, 0.2),
        "FacilityDonor": (5.0 / 7.0, 0.0, 2.0 / 7.0),
    }.items():
        started = time.perf_counter()
        facility, global_weight, donor_weight = weights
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
        ordered = tuple(ids[index] for index in plan.order_indices)
        queues[method] = ablation.reorder_actions(template, ordered)
        build_rows.append(
            {
                "unit_id": fold.unit_id,
                "method_id": method,
                "facility_weight": facility,
                "global_class_weight": global_weight,
                "donor_class_weight": donor_weight,
                "runtime_seconds": time.perf_counter() - started,
                "sequence_sha256": plan.certificate.sequence_sha256,
                "certificate_pass": (
                    plan.certificate.all_groups_emitted_once
                    and plan.certificate.objective_monotone
                    and plan.certificate.greedy_marginals_nonincreasing
                ),
            }
        )
    for method in ("PredictedClassRoundRobin", "DonorClassRoundRobin"):
        started = time.perf_counter()
        ordered = ablation.round_robin_order(
            method, probabilities, sizes, ids, donors
        )
        queues[method] = ablation.reorder_actions(template, ordered)
        build_rows.append(
            {
                "unit_id": fold.unit_id,
                "method_id": method,
                "facility_weight": "",
                "global_class_weight": "",
                "donor_class_weight": "",
                "runtime_seconds": time.perf_counter() - started,
                "sequence_sha256": "",
                "certificate_pass": True,
            }
        )
    return queues, build_rows


def pareto(records: Sequence[Mapping[str, object]]) -> set[str]:
    output = set()
    for candidate in records:
        dominated = any(
            other["method_id"] != candidate["method_id"]
            and float(other["equal_dataset_rare_auc"])
            >= float(candidate["equal_dataset_rare_auc"])
            and float(other["equal_dataset_common_auc"])
            >= float(candidate["equal_dataset_common_auc"])
            and (
                float(other["equal_dataset_rare_auc"])
                > float(candidate["equal_dataset_rare_auc"])
                or float(other["equal_dataset_common_auc"])
                > float(candidate["equal_dataset_common_auc"])
            )
            for other in records
        )
        if not dominated:
            output.add(str(candidate["method_id"]))
    return output


def main() -> None:
    started = time.perf_counter()
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("retrospective strong-baseline output exists; refusing to overwrite")
    config = base.read_json(P34_CONFIG)
    budgets = tuple(map(float, config["action_budgets"]))
    folds = [load_fold(unit, config) for unit in UNITS]
    build_rows = []
    unit_rows = []
    donor_rows = []
    for fold in folds:
        new_queues, current_build = build_new_queues(fold)
        build_rows.extend(current_build)
        queues = {**fold.plans, **new_queues}
        for method, actions in queues.items():
            metrics = evaluate_action_queue(
                actions,
                fold.outcomes,
                primary_rare_labels=fold.eligibility.primary_rare_labels,
                common_labels=fold.eligibility.common_labels,
                directfine_action_count=len(fold.plans["DirectFine"]),
                budget_fractions=budgets,
            )
            unit_rows.append(
                {
                    "unit_id": fold.unit_id,
                    "dataset_id": DATASET_BY_UNIT[fold.unit_id],
                    "method_id": method,
                    "macro_primary_rare_recall_auc": metrics.macro_primary_rare_recall_auc,
                    "macro_common_recall_auc": metrics.macro_common_recall_auc,
                    "primary_rare_label_count": len(
                        fold.eligibility.primary_rare_labels
                    ),
                    "common_label_count": len(fold.eligibility.common_labels),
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
                            "dataset_id": DATASET_BY_UNIT[fold.unit_id],
                            "donor_id": donor,
                            "label_family": family,
                            "method_id": method,
                            **values,
                        }
                    )
    methods = sorted({row["method_id"] for row in unit_rows})
    datasets = sorted(set(DATASET_BY_UNIT.values()))
    unit_lookup = {
        (row["unit_id"], row["method_id"]): row for row in unit_rows
    }
    dataset_rows = []
    for dataset in datasets:
        units = [unit for unit, value in DATASET_BY_UNIT.items() if value == dataset]
        for method in methods:
            values = [unit_lookup[(unit, method)] for unit in units]
            dataset_rows.append(
                {
                    "dataset_id": dataset,
                    "method_id": method,
                    "execution_unit_count": len(units),
                    "rare_auc": float(
                        np.mean(
                            [row["macro_primary_rare_recall_auc"] for row in values]
                        )
                    ),
                    "common_auc": float(
                        np.mean([row["macro_common_recall_auc"] for row in values])
                    ),
                }
            )
    dataset_lookup = {
        (row["dataset_id"], row["method_id"]): row for row in dataset_rows
    }
    aggregate_rows = []
    for method in methods:
        values = [dataset_lookup[(dataset, method)] for dataset in datasets]
        common_differences = [
            float(row["common_auc"])
            - float(dataset_lookup[(row["dataset_id"], "FacilityLocation")]["common_auc"])
            for row in values
        ]
        rare_values = [float(row["rare_auc"]) for row in values]
        aggregate_rows.append(
            {
                "method_id": method,
                "equal_dataset_rare_auc": float(np.mean(rare_values)),
                "equal_dataset_common_auc": float(
                    np.mean([row["common_auc"] for row in values])
                ),
                "minimum_dataset_rare_auc": min(rare_values),
                "maximum_dataset_rare_auc": max(rare_values),
                "minimum_common_difference_vs_facility": min(common_differences),
                "safe_in_all_four_datasets_at_minus_0_02": all(
                    value > COMMON_MARGIN for value in common_differences
                ),
                "safety_passing_dataset_count": sum(
                    value > COMMON_MARGIN for value in common_differences
                ),
            }
        )
    front = pareto(aggregate_rows)
    safe = sorted(
        (
            row
            for row in aggregate_rows
            if row["safe_in_all_four_datasets_at_minus_0_02"]
        ),
        key=lambda row: (-float(row["equal_dataset_rare_auc"]), row["method_id"]),
    )
    ranks = {row["method_id"]: index for index, row in enumerate(safe, start=1)}
    for row in aggregate_rows:
        row["pareto_front"] = row["method_id"] in front
        row["safety_constrained_rare_rank"] = ranks.get(row["method_id"], "")
    scrive = next(row for row in aggregate_rows if row["method_id"] == "scRIVE")
    checks = {
        "all_new_queue_certificates_pass": all(
            bool(row["certificate_pass"]) for row in build_rows
        ),
        "all_four_retrospective_datasets_evaluated": len(datasets) == 4,
        "both_round_robin_baselines_evaluated": {
            "PredictedClassRoundRobin",
            "DonorClassRoundRobin",
        }.issubset(methods),
        "scrive_on_equal_dataset_pareto_front": bool(scrive["pareto_front"]),
    }
    decision = (
        "RETROSPECTIVE_STRONG_BASELINE_AUDIT_COMPLETE"
        if all(checks.values())
        else "RETROSPECTIVE_STRONG_BASELINE_AUDIT_FAILED"
    )
    STAGE.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "queue_build_audit.tsv.gz": build_rows,
        "unit_method_metrics.tsv.gz": unit_rows,
        "dataset_method_metrics.tsv.gz": dataset_rows,
        "equal_dataset_summary.tsv.gz": aggregate_rows,
        "donor_method_metrics.tsv.gz": donor_rows,
    }.items():
        base.write_tsv_gz(STAGE / name, rows, list(rows[0]))
    base.write_json(STAGE / "integrity_checks.json", checks)
    report = f"""# Retrospective strong-baseline audit

Four previously accessed atlases were re-evaluated with the locked scRIVE
objective, FacilityDonor, predicted-class round-robin, and donor-by-class
round-robin queues. These analyses are retrospective breadth checks, not new
independent confirmation.

Equal-dataset scRIVE rare-state AUC was
{float(scrive['equal_dataset_rare_auc']):.6f}, common-state AUC was
{float(scrive['equal_dataset_common_auc']):.6f}, Pareto-front status was
{scrive['pareto_front']}, and its safety-constrained rare rank was
{scrive['safety_constrained_rare_rank'] or 'not eligible'}.

Decision: `{decision}`
"""
    (STAGE / "REPORT.md").write_text(report, encoding="utf-8")
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "analysis_status": "post_hoc_retrospective_breadth",
        "public_method_name": "scRIVE",
        "dataset_count": len(datasets),
        "execution_unit_count": len(folds),
        "method_count": len(methods),
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "p34_outcome_config_sha256": base.sha256(P34_CONFIG),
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
                "runtime_seconds": receipt["runtime_seconds"],
                "scrive": scrive,
                "safe_methods": [row["method_id"] for row in safe],
                "pareto_methods": sorted(front),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
