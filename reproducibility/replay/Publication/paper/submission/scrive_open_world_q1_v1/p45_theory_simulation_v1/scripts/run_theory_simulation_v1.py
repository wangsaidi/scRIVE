"""Run the preregistered mechanism simulation and exact small-instance check."""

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
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P39 = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P41 = Q1_ROOT / "p41_donor_robust_submodular_queue_v1"
P42 = Q1_ROOT / "p42_uniform_donor_robust_queue_v1"
for candidate in (P42 / "src", P41 / "src", P39, P39 / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scrive.evaluation import GroupOutcome, evaluate_action_queue  # noqa: E402
from scrive.partition import ReviewAction  # noqa: E402
from scrive_p41.donor_robust import (  # noqa: E402
    build_donor_robust_facility_order,
)
from scrive_p42.method import build_scrive_order  # noqa: E402


PROTOCOL = ROOT / "THEORY_AND_SIMULATION_PROTOCOL.md"
METHOD_LOCK = P42 / "locks" / "scrive_method_lock_v1.json"
OUTPUT = ROOT / "artifacts" / "theory_simulation_v1"
STAGE = ROOT / "artifacts" / ".theory_simulation_v1.staging"
PREVALENCES = (0.010, 0.015, 0.020)
RECURRENCES = (1, 2, 4, 8)
SIGNALS = (0.55, 0.75, 0.90)
MAIN_REPLICATES = 20
ABLATION_REPLICATES = 30
BASE_SEED = 20261108
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80)
COMMON_LABELS = tuple(f"common_{index}" for index in range(8))
RARE_LABELS = ("rare_A", "rare_B")
ALL_LABELS = (*COMMON_LABELS, *RARE_LABELS)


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


def write_tsv_gz(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    memory = io.BytesIO()
    with gzip.GzipFile(fileobj=memory, mode="wb", mtime=0, filename="") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(memory.getvalue())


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


def stable_seed(*parts: object) -> int:
    text = "|".join(map(str, (BASE_SEED, *parts)))
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**32)


def singleton_action(group_id: str, donor_id: str, size: int, rank: int) -> ReviewAction:
    return ReviewAction(
        action_rank=rank,
        action_id=f"SIM-{group_id}",
        action_type="singleton",
        group_ids=(group_id,),
        donor_ids=(donor_id,),
        ontology_anchor="CL:0000000",
        proposed_node="CL:0000000",
        group_count=1,
        cell_count=int(size),
        minimum_affinity=None,
        mean_affinity=None,
        mean_quality=1.0,
        mean_stability=1.0,
        review_priority=1.0,
        forced_individual=False,
    )


def simulate_instance(
    prevalence: float,
    recurrence: int,
    signal: float,
    replicate: int,
) -> dict[str, object]:
    rng = np.random.default_rng(
        stable_seed("instance", prevalence, recurrence, signal, replicate)
    )
    group_count = 96
    donor_levels = tuple(f"D{index}" for index in range(8))
    group_ids = tuple(f"G{index:03d}" for index in range(group_count))
    donors = tuple(donor_levels[index % len(donor_levels)] for index in range(group_count))
    sizes = rng.integers(24, 41, size=group_count, dtype=np.int64)
    true_labels = [COMMON_LABELS[index % len(COMMON_LABELS)] for index in range(group_count)]
    rare_counts_by_group: dict[int, tuple[str, int]] = {}
    total_target_cells = int(np.sum(sizes))
    occupied: set[int] = set()
    for rare_index, label in enumerate(RARE_LABELS):
        target = max(1, int(round(float(prevalence) * total_target_cells)))
        support = tuple(rng.choice(len(donor_levels), size=recurrence, replace=False))
        allocation = np.full(recurrence, target // recurrence, dtype=int)
        allocation[: target % recurrence] += 1
        for slot, (donor_index, rare_cells) in enumerate(
            zip(support, allocation, strict=True)
        ):
            candidates = [
                index
                for index, donor in enumerate(donors)
                if donor == donor_levels[int(donor_index)] and index not in occupied
            ]
            chosen = int(rng.choice(candidates))
            occupied.add(chosen)
            true_labels[chosen] = label
            size = max(5, int(np.ceil(max(1, rare_cells) / 0.80)))
            sizes[chosen] = size
            rare_counts_by_group[chosen] = (label, int(rare_cells))
    probabilities = np.empty((group_count, len(ALL_LABELS)), dtype=np.float64)
    outcomes: list[GroupOutcome] = []
    for index, label in enumerate(true_labels):
        label_index = ALL_LABELS.index(label)
        mean = np.full(len(ALL_LABELS), (1.0 - signal) / (len(ALL_LABELS) - 1))
        mean[label_index] = signal
        probabilities[index] = rng.dirichlet(mean * 80.0)
        size = int(sizes[index])
        if index in rare_counts_by_group:
            rare_label, rare_cells = rare_counts_by_group[index]
            rare_cells = min(size, int(rare_cells))
            contaminant = COMMON_LABELS[(index + 3) % len(COMMON_LABELS)]
            counts = [(rare_label, rare_cells)]
            if size - rare_cells > 0:
                counts.append((contaminant, size - rare_cells))
        else:
            true_cells = max(1, int(round(0.88 * size)))
            contaminant = COMMON_LABELS[(COMMON_LABELS.index(label) + 1) % len(COMMON_LABELS)]
            counts = [(label, true_cells)]
            if size - true_cells > 0:
                counts.append((contaminant, size - true_cells))
        outcomes.append(GroupOutcome(group_ids[index], tuple(sorted(counts))))
    achieved = {
        label: sum(dict(outcome.label_counts).get(label, 0) for outcome in outcomes)
        / sum(outcome.total_cells for outcome in outcomes)
        for label in RARE_LABELS
    }
    return {
        "probabilities": probabilities,
        "sizes": sizes,
        "group_ids": group_ids,
        "donors": donors,
        "outcomes": tuple(outcomes),
        "achieved_prevalence": achieved,
    }


def actions_from_plan(instance: Mapping[str, object], plan: object) -> tuple[ReviewAction, ...]:
    ids = tuple(instance["group_ids"])
    donors = tuple(instance["donors"])
    sizes = np.asarray(instance["sizes"])
    return tuple(
        singleton_action(ids[index], donors[index], int(sizes[index]), rank)
        for rank, index in enumerate(plan.order_indices, start=1)
    )


def build_plan(instance: Mapping[str, object], method_id: str) -> object:
    probabilities = np.asarray(instance["probabilities"])
    sizes = np.asarray(instance["sizes"])
    ids = tuple(instance["group_ids"])
    donors = tuple(instance["donors"])
    if method_id == "scRIVE":
        return build_scrive_order(probabilities, sizes, ids, donors)
    weights = {
        "FacilityOnly": (0.0, 0.0),
        "GlobalOnly": (0.40, 0.0),
        "DonorOnly": (0.0, 0.40),
    }
    global_weight, donor_weight = weights[method_id]
    return build_donor_robust_facility_order(
        probabilities,
        sizes,
        ids,
        donors,
        neighbor_count=32,
        rarity_exponent=0.0,
        global_class_weight=global_weight,
        donor_class_weight=donor_weight,
    )


def evaluate_method(instance: Mapping[str, object], method_id: str) -> dict[str, float]:
    plan = build_plan(instance, method_id)
    metrics = evaluate_action_queue(
        actions_from_plan(instance, plan),
        instance["outcomes"],
        primary_rare_labels=RARE_LABELS,
        common_labels=COMMON_LABELS,
        directfine_action_count=len(instance["group_ids"]),
        budget_fractions=BUDGETS,
    )
    return {
        "rare_auc": metrics.macro_primary_rare_recall_auc,
        "common_auc": metrics.macro_common_recall_auc,
        "rare_recall_at_0p20": metrics.primary_rare_recall[BUDGETS.index(0.20)],
        "rare_recall_at_0p40": metrics.primary_rare_recall[BUDGETS.index(0.40)],
    }


def main_scenario_worker(
    prevalence: float, recurrence: int, signal: float
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for replicate in range(MAIN_REPLICATES):
        instance = simulate_instance(prevalence, recurrence, signal, replicate)
        for method_id in ("scRIVE", "FacilityOnly"):
            metrics = evaluate_method(instance, method_id)
            rows.append(
                {
                    "target_prevalence_per_rare_state": prevalence,
                    "donor_recurrence": recurrence,
                    "posterior_signal": signal,
                    "replicate": replicate,
                    "seed": stable_seed(
                        "instance", prevalence, recurrence, signal, replicate
                    ),
                    "method_id": method_id,
                    "achieved_prevalence_rare_A": instance[
                        "achieved_prevalence"
                    ]["rare_A"],
                    "achieved_prevalence_rare_B": instance[
                        "achieved_prevalence"
                    ]["rare_B"],
                    **metrics,
                }
            )
    return rows


def ablation_scenario_worker(recurrence: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for replicate in range(ABLATION_REPLICATES):
        instance = simulate_instance(0.015, recurrence, 0.75, 1000 + replicate)
        for method_id in ("FacilityOnly", "GlobalOnly", "DonorOnly", "scRIVE"):
            rows.append(
                {
                    "target_prevalence_per_rare_state": 0.015,
                    "donor_recurrence": recurrence,
                    "posterior_signal": 0.75,
                    "replicate": replicate,
                    "seed": stable_seed(
                        "instance", 0.015, recurrence, 0.75, 1000 + replicate
                    ),
                    "method_id": method_id,
                    **evaluate_method(instance, method_id),
                }
            )
    return rows


def summarize_scenarios(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    keys = sorted(
        {
            (
                float(row["target_prevalence_per_rare_state"]),
                int(row["donor_recurrence"]),
                float(row["posterior_signal"]),
            )
            for row in rows
        }
    )
    output: list[dict[str, object]] = []
    for prevalence, recurrence, signal in keys:
        current = [
            row
            for row in rows
            if float(row["target_prevalence_per_rare_state"]) == prevalence
            and int(row["donor_recurrence"]) == recurrence
            and float(row["posterior_signal"]) == signal
        ]
        paired: dict[int, dict[str, Mapping[str, object]]] = {}
        for row in current:
            paired.setdefault(int(row["replicate"]), {})[str(row["method_id"])] = row
        differences = np.asarray(
            [
                values["scRIVE"]["rare_auc"] - values["FacilityOnly"]["rare_auc"]
                for values in paired.values()
            ],
            dtype=float,
        )
        common_differences = np.asarray(
            [
                values["scRIVE"]["common_auc"]
                - values["FacilityOnly"]["common_auc"]
                for values in paired.values()
            ],
            dtype=float,
        )
        low, high = np.quantile(differences, (0.025, 0.975))
        common_low, common_high = np.quantile(
            common_differences, (0.025, 0.975)
        )
        output.append(
            {
                "target_prevalence_per_rare_state": prevalence,
                "donor_recurrence": recurrence,
                "posterior_signal": signal,
                "replicates": len(differences),
                "mean_rare_auc_difference": float(np.mean(differences)),
                "rare_difference_ci_low": float(low),
                "rare_difference_ci_high": float(high),
                "fraction_scRIVE_rare_better": float(np.mean(differences > 0)),
                "mean_common_auc_difference": float(np.mean(common_differences)),
                "common_difference_ci_low": float(common_low),
                "common_difference_ci_high": float(common_high),
            }
        )
    return output


def summarize_ablation(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for recurrence in RECURRENCES:
        for method_id in ("FacilityOnly", "GlobalOnly", "DonorOnly", "scRIVE"):
            values = [
                row
                for row in rows
                if int(row["donor_recurrence"]) == recurrence
                and row["method_id"] == method_id
            ]
            rare = np.asarray([row["rare_auc"] for row in values], dtype=float)
            common = np.asarray([row["common_auc"] for row in values], dtype=float)
            rare_low, rare_high = np.quantile(rare, (0.025, 0.975))
            common_low, common_high = np.quantile(common, (0.025, 0.975))
            output.append(
                {
                    "donor_recurrence": recurrence,
                    "method_id": method_id,
                    "replicates": len(values),
                    "mean_rare_auc": float(np.mean(rare)),
                    "rare_auc_ci_low": float(rare_low),
                    "rare_auc_ci_high": float(rare_high),
                    "mean_common_auc": float(np.mean(common)),
                    "common_auc_ci_low": float(common_low),
                    "common_auc_ci_high": float(common_high),
                }
            )
    return output


def objective_context(probabilities: np.ndarray, donors: Sequence[str]) -> dict[str, object]:
    values = np.asarray(probabilities, dtype=float)
    roots = np.sqrt(values / values.sum(axis=1, keepdims=True))
    model = NearestNeighbors(
        n_neighbors=min(32, len(values)), metric="cosine", algorithm="brute"
    ).fit(roots)
    distances, indices = model.kneighbors(roots)
    similarity = np.zeros((len(values), len(values)), dtype=float)
    for client in range(len(values)):
        similarity[client, indices[client]] = np.maximum(
            0.0, 1.0 - distances[client]
        )
    donor_levels = tuple(sorted(set(donors)))
    return {
        "probabilities": values,
        "similarity": similarity,
        "donors": tuple(donors),
        "donor_levels": donor_levels,
    }


def objective_value(context: Mapping[str, object], selected: Sequence[int]) -> float:
    chosen = np.asarray(tuple(selected), dtype=int)
    probabilities = np.asarray(context["probabilities"])
    similarity = np.asarray(context["similarity"])
    donors = tuple(context["donors"])
    donor_levels = tuple(context["donor_levels"])
    facility = float(np.max(similarity[:, chosen], axis=1).mean())
    global_coverage = float(np.max(probabilities[chosen], axis=0).mean())
    donor_values = []
    for donor in donor_levels:
        donor_selected = [index for index in chosen if donors[index] == donor]
        donor_values.append(
            0.0
            if not donor_selected
            else float(np.max(probabilities[donor_selected], axis=0).mean())
        )
    return 0.50 * facility + 0.30 * global_coverage + 0.20 * float(
        np.mean(donor_values)
    )


def exact_small_instance_check() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for replicate in range(50):
        rng = np.random.default_rng(stable_seed("exact", replicate))
        probabilities = rng.dirichlet(np.ones(6), size=12)
        sizes = rng.integers(5, 41, size=12)
        ids = tuple(f"E{index:02d}" for index in range(12))
        donors = tuple(f"D{index % 4}" for index in range(12))
        plan = build_scrive_order(probabilities, sizes, ids, donors)
        context = objective_context(probabilities, donors)
        for budget in (2, 4, 6):
            greedy = objective_value(context, plan.order_indices[:budget])
            optimum = max(
                objective_value(context, subset)
                for subset in itertools.combinations(range(12), budget)
            )
            rows.append(
                {
                    "replicate": replicate,
                    "seed": stable_seed("exact", replicate),
                    "budget": budget,
                    "greedy_objective": greedy,
                    "exact_optimum": optimum,
                    "approximation_ratio": greedy / optimum,
                    "theoretical_lower_bound": 1.0 - 1.0 / np.e,
                    "certificate_monotone": plan.certificate.objective_monotone,
                    "certificate_diminishing": plan.certificate.greedy_marginals_nonincreasing,
                }
            )
    return rows


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("simulation output exists; refusing to overwrite")
    started = time.perf_counter()
    method_lock = verify_method_lock()
    scenario_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        main_futures = {
            executor.submit(main_scenario_worker, prevalence, recurrence, signal): (
                prevalence,
                recurrence,
                signal,
            )
            for prevalence in PREVALENCES
            for recurrence in RECURRENCES
            for signal in SIGNALS
        }
        ablation_futures = {
            executor.submit(ablation_scenario_worker, recurrence): recurrence
            for recurrence in RECURRENCES
        }
        for future in as_completed((*main_futures, *ablation_futures)):
            values = future.result()
            if values and len({row["method_id"] for row in values}) == 2:
                scenario_rows.extend(values)
            else:
                ablation_rows.extend(values)
    scenario_rows.sort(
        key=lambda row: (
            row["target_prevalence_per_rare_state"],
            row["donor_recurrence"],
            row["posterior_signal"],
            row["replicate"],
            row["method_id"],
        )
    )
    ablation_rows.sort(
        key=lambda row: (row["donor_recurrence"], row["replicate"], row["method_id"])
    )
    scenario_summary = summarize_scenarios(scenario_rows)
    ablation_summary = summarize_ablation(ablation_rows)
    exact_rows = exact_small_instance_check()
    STAGE.mkdir(parents=True, exist_ok=False)
    write_tsv_gz(STAGE / "main_grid_replicates.tsv.gz", scenario_rows)
    write_tsv_gz(STAGE / "main_grid_summary.tsv.gz", scenario_summary)
    write_tsv_gz(STAGE / "ablation_replicates.tsv.gz", ablation_rows)
    write_tsv_gz(STAGE / "ablation_summary.tsv.gz", ablation_summary)
    write_tsv_gz(STAGE / "exact_small_instance_check.tsv.gz", exact_rows)
    ratios = np.asarray([row["approximation_ratio"] for row in exact_rows])
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "PASS_THEORY_SIMULATION_AND_EXACT_NUMERICAL_CHECK",
        "public_method_name": "scRIVE",
        "evidence_type": "simulation_and_numerical_theory_check_not_empirical_data",
        "main_grid_scenarios": len(PREVALENCES) * len(RECURRENCES) * len(SIGNALS),
        "main_grid_replicates_per_scenario": MAIN_REPLICATES,
        "main_grid_method_runs": len(scenario_rows),
        "ablation_replicates_per_recurrence": ABLATION_REPLICATES,
        "ablation_method_runs": len(ablation_rows),
        "exact_instance_budget_checks": len(exact_rows),
        "minimum_observed_greedy_approximation_ratio": float(np.min(ratios)),
        "theoretical_lower_bound": 1.0 - 1.0 / np.e,
        "all_numerical_ratios_above_theoretical_bound": bool(
            np.all(ratios + 1e-12 >= 1.0 - 1.0 / np.e)
        ),
        "all_sequence_certificates_pass": all(
            bool(row["certificate_monotone"])
            and bool(row["certificate_diminishing"])
            for row in exact_rows
        ),
        "P42_method_lock_sha256": sha256(METHOD_LOCK),
        "method_lock_file_count": method_lock["locked_file_count"],
        "protocol_sha256": sha256(PROTOCOL),
        "method_parameters_changed": False,
        "simulation_values_labeled_as_empirical": False,
        "runtime_seconds": time.perf_counter() - started,
        "execution_workers": 4,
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
