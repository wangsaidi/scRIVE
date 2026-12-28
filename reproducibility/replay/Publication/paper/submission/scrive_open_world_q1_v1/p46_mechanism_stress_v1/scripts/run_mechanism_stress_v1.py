"""Run the preregistered scarce-budget mechanism stress test."""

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
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P39 = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P41 = Q1_ROOT / "p41_donor_robust_submodular_queue_v1"
P42 = Q1_ROOT / "p42_uniform_donor_robust_queue_v1"
for candidate in (P42 / "src", P41 / "src", P39, P39 / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scrive_p41.donor_robust import build_donor_robust_facility_order  # noqa: E402
from scrive_p42.method import build_scrive_order  # noqa: E402


PROTOCOL = ROOT / "MECHANISM_STRESS_PROTOCOL.md"
REGISTRY = ROOT / "config" / "mechanism_stress_registry_v1.json"
METHOD_LOCK = P42 / "locks" / "scrive_method_lock_v1.json"
OUTPUT = ROOT / "artifacts" / "mechanism_stress_v1"
STAGE = ROOT / "artifacts" / ".mechanism_stress_v1.staging"

COMMON_LABELS = tuple(f"common_{index}" for index in range(8))
RARE_LABELS = tuple(f"rare_{index}" for index in range(4))
POSTERIOR_CLASSES = (*COMMON_LABELS, *(f"rare_proxy_{index}" for index in range(4)))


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
        json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def write_tsv_gz(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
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
    expected_decision = (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    )
    if lock.get("decision") != expected_decision:
        raise RuntimeError("P42 method lock changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = Q1_ROOT / str(relative)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"method-locked file changed: {relative}")
    return lock


def stable_seed(base_seed: int, *parts: object) -> int:
    value = "|".join(map(str, (base_seed, *parts)))
    return int(hashlib.sha256(value.encode()).hexdigest()[:16], 16) % (2**32)


def simulate_instance(
    *,
    signal: float,
    recurrence: int,
    decoy_fraction: float,
    replicate: int,
    base_seed: int,
    group_count: int = 256,
) -> dict[str, object]:
    seed = stable_seed(base_seed, "instance", signal, recurrence, decoy_fraction, replicate)
    rng = np.random.default_rng(seed)
    donor_levels = tuple(f"D{index}" for index in range(8))
    donors_array = np.repeat(np.asarray(donor_levels, dtype=object), group_count // 8)
    rng.shuffle(donors_array)
    donors = tuple(map(str, donors_array))
    group_ids = tuple(
        "G-" + hashlib.sha256(f"{seed}|group|{index}".encode()).hexdigest()[:16]
        for index in range(group_count)
    )
    sizes = rng.integers(24, 41, size=group_count, dtype=np.int64)

    common_assignment = np.resize(np.asarray(COMMON_LABELS, dtype=object), group_count)
    rng.shuffle(common_assignment)
    outcome_profiles: list[dict[str, int]] = []
    for index, common_label in enumerate(common_assignment):
        size = int(sizes[index])
        primary = max(5, int(round(0.88 * size)))
        contaminant = COMMON_LABELS[(COMMON_LABELS.index(str(common_label)) + 1) % 8]
        profile = {str(common_label): primary}
        if size - primary:
            profile[contaminant] = size - primary
        outcome_profiles.append(profile)

    rare_index_to_proxy: dict[int, int] = {}
    occupied: set[int] = set()
    for rare_index, rare_label in enumerate(RARE_LABELS):
        support_donors = tuple(
            map(str, rng.choice(donor_levels, size=recurrence, replace=False))
        )
        for donor in support_donors:
            candidates = [
                index
                for index, value in enumerate(donors)
                if value == donor and index not in occupied
            ]
            chosen = int(rng.choice(candidates))
            occupied.add(chosen)
            rare_index_to_proxy[chosen] = rare_index
            size = int(sizes[chosen])
            rare_cells = max(5, int(round(0.75 * size)))
            paired_common = COMMON_LABELS[rare_index % len(COMMON_LABELS)]
            profile = {rare_label: rare_cells}
            if size - rare_cells:
                profile[paired_common] = size - rare_cells
            outcome_profiles[chosen] = profile

    nonrare = [index for index in range(group_count) if index not in occupied]
    decoy_count = int(round(decoy_fraction * len(nonrare)))
    decoy_indices = tuple(map(int, rng.choice(nonrare, size=decoy_count, replace=False)))
    decoy_index_to_proxy = {
        index: slot % len(RARE_LABELS) for slot, index in enumerate(decoy_indices)
    }

    probabilities = np.empty((group_count, len(POSTERIOR_CLASSES)), dtype=np.float64)
    for index in range(group_count):
        if index in rare_index_to_proxy or index in decoy_index_to_proxy:
            proxy = rare_index_to_proxy.get(index, decoy_index_to_proxy.get(index))
            if proxy is None:
                raise AssertionError("proxy assignment missing")
            if index in rare_index_to_proxy:
                common_label = COMMON_LABELS[proxy % len(COMMON_LABELS)]
            else:
                common_label = str(common_assignment[index])
            mean = np.full(len(POSTERIOR_CLASSES), (0.50 - signal) / 10.0)
            mean[COMMON_LABELS.index(common_label)] = 0.50
            mean[len(COMMON_LABELS) + proxy] = signal
        else:
            common_label = str(common_assignment[index])
            mean = np.full(len(POSTERIOR_CLASSES), 0.20 / 11.0)
            mean[COMMON_LABELS.index(common_label)] = 0.80
        probabilities[index] = rng.dirichlet(mean * 120.0)

    return {
        "seed": seed,
        "probabilities": probabilities,
        "sizes": sizes,
        "group_ids": group_ids,
        "donors": donors,
        "outcomes": tuple(outcome_profiles),
        "rare_group_count": len(occupied),
        "decoy_group_count": decoy_count,
    }


def null_shuffle_within_donor(
    instance: Mapping[str, object], *, seed: int
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    donors = tuple(instance["donors"])
    profiles = list(instance["outcomes"])
    shuffled = list(profiles)
    for donor in sorted(set(donors)):
        indices = np.asarray([i for i, value in enumerate(donors) if value == donor])
        source = indices.copy()
        rng.shuffle(source)
        for target_index, source_index in zip(indices, source, strict=True):
            shuffled[int(target_index)] = profiles[int(source_index)]
    output = dict(instance)
    output["outcomes"] = tuple(shuffled)
    return output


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


def normalized_auc(budgets: Sequence[float], values: Sequence[float]) -> float:
    x = np.asarray((0.0, *budgets), dtype=float)
    y = np.asarray((0.0, *values), dtype=float)
    return float(np.trapezoid(y, x) / x[-1])


def evaluate_order(
    instance: Mapping[str, object],
    order: Sequence[int],
    budgets: Sequence[float],
    recurrence: int,
) -> dict[str, float]:
    outcomes = tuple(instance["outcomes"])
    donors = tuple(instance["donors"])
    n_groups = len(order)
    rare_curve: list[float] = []
    common_curve: list[float] = []
    donor_curve: list[float] = []
    for budget in budgets:
        count = max(1, min(n_groups, int(math.ceil(float(budget) * n_groups))))
        selected = tuple(order[:count])

        def qualifying(label: str, index: int) -> bool:
            profile = outcomes[index]
            total = sum(profile.values())
            cells = int(profile.get(label, 0))
            return cells >= 5 and cells / total >= 0.50

        rare_curve.append(
            float(np.mean([any(qualifying(label, i) for i in selected) for label in RARE_LABELS]))
        )
        common_curve.append(
            float(
                np.mean(
                    [any(qualifying(label, i) for i in selected) for label in COMMON_LABELS]
                )
            )
        )
        if recurrence >= 2:
            donor_curve.append(
                float(
                    np.mean(
                        [
                            len({donors[i] for i in selected if qualifying(label, i)}) >= 2
                            for label in RARE_LABELS
                        ]
                    )
                )
            )
        else:
            donor_curve.append(float("nan"))

    metrics: dict[str, float] = {
        "rare_auc": normalized_auc(budgets, rare_curve),
        "common_auc": normalized_auc(budgets, common_curve),
        "donor_supported_rare_auc": (
            normalized_auc(budgets, donor_curve) if recurrence >= 2 else float("nan")
        ),
    }
    for budget, rare, common, donor in zip(
        budgets, rare_curve, common_curve, donor_curve, strict=True
    ):
        suffix = str(budget).replace(".", "p")
        metrics[f"rare_recall_{suffix}"] = rare
        metrics[f"common_recall_{suffix}"] = common
        metrics[f"donor_supported_rare_recall_{suffix}"] = donor
    return metrics


def evaluate_method(
    instance: Mapping[str, object],
    method_id: str,
    budgets: Sequence[float],
    recurrence: int,
) -> dict[str, object]:
    plan = build_plan(instance, method_id)
    certificate = plan.certificate
    metrics = evaluate_order(instance, plan.order_indices, budgets, recurrence)
    return {
        **metrics,
        "certificate_all_groups_once": bool(certificate.all_groups_emitted_once),
        "certificate_monotone": bool(certificate.objective_monotone),
        "certificate_diminishing": bool(certificate.greedy_marginals_nonincreasing),
        "sequence_sha256": certificate.sequence_sha256,
    }


def main_scenario_worker(
    signal: float,
    recurrence: int,
    decoy_fraction: float,
    registry: Mapping[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    budgets = tuple(map(float, registry["action_budgets"]))
    for replicate in range(int(registry["main_replicates_per_scenario"])):
        instance = simulate_instance(
            signal=signal,
            recurrence=recurrence,
            decoy_fraction=decoy_fraction,
            replicate=replicate,
            base_seed=int(registry["base_seed"]),
            group_count=int(registry["group_count"]),
        )
        for method_id in registry["main_methods"]:
            rows.append(
                {
                    "posterior_signal": signal,
                    "donor_recurrence": recurrence,
                    "posterior_decoy_fraction": decoy_fraction,
                    "replicate": replicate,
                    "seed": instance["seed"],
                    "method_id": method_id,
                    "rare_group_count": instance["rare_group_count"],
                    "decoy_group_count": instance["decoy_group_count"],
                    **evaluate_method(instance, str(method_id), budgets, recurrence),
                }
            )
    return rows


def ablation_worker(registry: Mapping[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    budgets = tuple(map(float, registry["action_budgets"]))
    for replicate in range(int(registry["ablation_replicates"])):
        instance = simulate_instance(
            signal=0.30,
            recurrence=2,
            decoy_fraction=0.05,
            replicate=10_000 + replicate,
            base_seed=int(registry["base_seed"]),
            group_count=int(registry["group_count"]),
        )
        for method_id in registry["ablation_methods"]:
            rows.append(
                {
                    "posterior_signal": 0.30,
                    "donor_recurrence": 2,
                    "posterior_decoy_fraction": 0.05,
                    "replicate": replicate,
                    "seed": instance["seed"],
                    "method_id": method_id,
                    **evaluate_method(instance, str(method_id), budgets, 2),
                }
            )
    return rows


def null_worker(registry: Mapping[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    budgets = tuple(map(float, registry["action_budgets"]))
    base_seed = int(registry["base_seed"])
    for replicate in range(int(registry["null_replicates"])):
        instance = simulate_instance(
            signal=0.30,
            recurrence=2,
            decoy_fraction=0.05,
            replicate=20_000 + replicate,
            base_seed=base_seed,
            group_count=int(registry["group_count"]),
        )
        null_instance = null_shuffle_within_donor(
            instance, seed=stable_seed(base_seed, "null", replicate)
        )
        for method_id in registry["null_methods"]:
            rows.append(
                {
                    "posterior_signal": 0.30,
                    "donor_recurrence": 2,
                    "posterior_decoy_fraction": 0.05,
                    "replicate": replicate,
                    "seed": instance["seed"],
                    "null_shuffle_seed": stable_seed(base_seed, "null", replicate),
                    "method_id": method_id,
                    **evaluate_method(null_instance, str(method_id), budgets, 2),
                }
            )
    return rows


def bootstrap_mean_interval(
    values: Sequence[float], *, replicates: int, seed: int
) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if not len(data):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(data), size=(replicates, len(data)))
    means = data[draws].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(data.mean()), float(low), float(high)


def paired_differences(
    rows: Sequence[Mapping[str, object]],
    method_a: str,
    method_b: str,
    metric: str,
) -> list[float]:
    paired: dict[tuple[object, ...], dict[str, Mapping[str, object]]] = {}
    for row in rows:
        key = (
            row.get("posterior_signal"),
            row.get("donor_recurrence"),
            row.get("posterior_decoy_fraction"),
            row["replicate"],
        )
        paired.setdefault(key, {})[str(row["method_id"])] = row
    return [
        float(values[method_a][metric]) - float(values[method_b][metric])
        for values in paired.values()
        if method_a in values
        and method_b in values
        and np.isfinite(float(values[method_a][metric]))
        and np.isfinite(float(values[method_b][metric]))
    ]


def summarize_main(
    rows: Sequence[Mapping[str, object]], registry: Mapping[str, object]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    bootstrap_replicates = int(registry["bootstrap_replicates"])
    bootstrap_seed = int(registry["bootstrap_seed"])
    scenarios = sorted(
        {
            (
                float(row["posterior_signal"]),
                int(row["donor_recurrence"]),
                float(row["posterior_decoy_fraction"]),
            )
            for row in rows
        }
    )
    for scenario_index, (signal, recurrence, decoy) in enumerate(scenarios):
        current = [
            row
            for row in rows
            if float(row["posterior_signal"]) == signal
            and int(row["donor_recurrence"]) == recurrence
            and float(row["posterior_decoy_fraction"]) == decoy
        ]
        rare = paired_differences(current, "scRIVE", "FacilityOnly", "rare_auc")
        common = paired_differences(current, "scRIVE", "FacilityOnly", "common_auc")
        donor = paired_differences(
            current, "scRIVE", "GlobalOnly", "donor_supported_rare_auc"
        )
        rare_stats = bootstrap_mean_interval(
            rare,
            replicates=bootstrap_replicates,
            seed=stable_seed(bootstrap_seed, "main", scenario_index, "rare"),
        )
        common_stats = bootstrap_mean_interval(
            common,
            replicates=bootstrap_replicates,
            seed=stable_seed(bootstrap_seed, "main", scenario_index, "common"),
        )
        donor_stats = bootstrap_mean_interval(
            donor,
            replicates=bootstrap_replicates,
            seed=stable_seed(bootstrap_seed, "main", scenario_index, "donor"),
        )
        output.append(
            {
                "posterior_signal": signal,
                "donor_recurrence": recurrence,
                "posterior_decoy_fraction": decoy,
                "replicates": len(rare),
                "mean_rare_auc_difference_scRIVE_minus_FacilityOnly": rare_stats[0],
                "rare_difference_bootstrap_95_low": rare_stats[1],
                "rare_difference_bootstrap_95_high": rare_stats[2],
                "fraction_scRIVE_rare_better": float(np.mean(np.asarray(rare) > 0)),
                "mean_common_auc_difference_scRIVE_minus_FacilityOnly": common_stats[0],
                "common_difference_bootstrap_95_low": common_stats[1],
                "common_difference_bootstrap_95_high": common_stats[2],
                "mean_donor_supported_difference_scRIVE_minus_GlobalOnly": donor_stats[0],
                "donor_supported_difference_bootstrap_95_low": donor_stats[1],
                "donor_supported_difference_bootstrap_95_high": donor_stats[2],
            }
        )
    return output


def summarize_methods(
    rows: Sequence[Mapping[str, object]], registry: Mapping[str, object], *, seed_tag: str
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    methods = sorted({str(row["method_id"]) for row in rows})
    for method_index, method in enumerate(methods):
        values = [row for row in rows if row["method_id"] == method]
        record: dict[str, object] = {"method_id": method, "replicates": len(values)}
        for metric_index, metric in enumerate(
            ("rare_auc", "common_auc", "donor_supported_rare_auc")
        ):
            stats = bootstrap_mean_interval(
                [float(row[metric]) for row in values],
                replicates=int(registry["bootstrap_replicates"]),
                seed=stable_seed(
                    int(registry["bootstrap_seed"]), seed_tag, method_index, metric_index
                ),
            )
            record[f"mean_{metric}"] = stats[0]
            record[f"{metric}_bootstrap_95_low"] = stats[1]
            record[f"{metric}_bootstrap_95_high"] = stats[2]
        output.append(record)
    return output


def certificates_pass(*tables: Sequence[Mapping[str, object]]) -> bool:
    return all(
        bool(row["certificate_all_groups_once"])
        and bool(row["certificate_monotone"])
        and bool(row["certificate_diminishing"])
        for table in tables
        for row in table
    )


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("P46 output exists; refusing to overwrite")
    started = time.perf_counter()
    registry = read_json(REGISTRY)
    method_lock = verify_method_lock()

    main_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                main_scenario_worker, float(signal), int(recurrence), float(decoy), registry
            ): (signal, recurrence, decoy)
            for signal in registry["rare_posterior_signals"]
            for recurrence in registry["rare_donor_recurrences"]
            for decoy in registry["posterior_decoy_fractions"]
        }
        for future in as_completed(futures):
            main_rows.extend(future.result())
    main_rows.sort(
        key=lambda row: (
            row["posterior_signal"],
            row["donor_recurrence"],
            row["posterior_decoy_fraction"],
            row["replicate"],
            row["method_id"],
        )
    )
    ablation_rows = ablation_worker(registry)
    null_rows = null_worker(registry)
    main_summary = summarize_main(main_rows, registry)
    ablation_summary = summarize_methods(
        ablation_rows, registry, seed_tag="ablation_summary"
    )
    null_method_summary = summarize_methods(null_rows, registry, seed_tag="null_summary")

    clean_rows = [row for row in main_rows if float(row["posterior_decoy_fraction"]) == 0]
    clean_diff = paired_differences(clean_rows, "scRIVE", "FacilityOnly", "rare_auc")
    clean_stats = bootstrap_mean_interval(
        clean_diff,
        replicates=int(registry["bootstrap_replicates"]),
        seed=stable_seed(int(registry["bootstrap_seed"]), "gate", "clean"),
    )
    recurrent_rows = [row for row in main_rows if int(row["donor_recurrence"]) >= 2]
    donor_diff = paired_differences(
        recurrent_rows, "scRIVE", "GlobalOnly", "donor_supported_rare_auc"
    )
    donor_stats = bootstrap_mean_interval(
        donor_diff,
        replicates=int(registry["bootstrap_replicates"]),
        seed=stable_seed(int(registry["bootstrap_seed"]), "gate", "donor"),
    )
    null_diff = paired_differences(null_rows, "scRIVE", "FacilityOnly", "rare_auc")
    null_stats = bootstrap_mean_interval(
        null_diff,
        replicates=int(registry["bootstrap_replicates"]),
        seed=stable_seed(int(registry["bootstrap_seed"]), "gate", "null"),
    )

    minimum_rare = min(
        float(row["mean_rare_auc_difference_scRIVE_minus_FacilityOnly"])
        for row in main_summary
    )
    minimum_common = min(
        float(row["mean_common_auc_difference_scRIVE_minus_FacilityOnly"])
        for row in main_summary
    )
    expected_main = (
        len(registry["rare_posterior_signals"])
        * len(registry["rare_donor_recurrences"])
        * len(registry["posterior_decoy_fractions"])
        * int(registry["main_replicates_per_scenario"])
        * len(registry["main_methods"])
    )
    expected_ablation = int(registry["ablation_replicates"]) * len(
        registry["ablation_methods"]
    )
    expected_null = int(registry["null_replicates"]) * len(registry["null_methods"])
    all_certificates = certificates_pass(main_rows, ablation_rows, null_rows)
    all_runs_retained = (
        len(main_rows) == expected_main
        and len(ablation_rows) == expected_ablation
        and len(null_rows) == expected_null
    )
    gate_rows = [
        {
            "gate_id": "clean_stratum_rare_superiority",
            "observed": clean_stats[1],
            "criterion": "> 0",
            "pass": clean_stats[1] > 0,
        },
        {
            "gate_id": "minimum_scenario_rare_difference",
            "observed": minimum_rare,
            "criterion": ">= -0.02",
            "pass": minimum_rare >= -0.02,
        },
        {
            "gate_id": "minimum_scenario_common_difference",
            "observed": minimum_common,
            "criterion": ">= -0.02",
            "pass": minimum_common >= -0.02,
        },
        {
            "gate_id": "pooled_donor_supported_noninferiority_vs_GlobalOnly",
            "observed": donor_stats[1],
            "criterion": ">= -0.01",
            "pass": donor_stats[1] >= -0.01,
        },
        {
            "gate_id": "null_interval_includes_zero",
            "observed": f"[{null_stats[1]}, {null_stats[2]}]",
            "criterion": "low <= 0 <= high",
            "pass": null_stats[1] <= 0 <= null_stats[2],
        },
        {
            "gate_id": "null_absolute_mean_below_0p02",
            "observed": abs(null_stats[0]),
            "criterion": "< 0.02",
            "pass": abs(null_stats[0]) < 0.02,
        },
        {
            "gate_id": "all_sequence_certificates",
            "observed": all_certificates,
            "criterion": "true",
            "pass": all_certificates,
        },
        {
            "gate_id": "all_runs_retained",
            "observed": all_runs_retained,
            "criterion": "true",
            "pass": all_runs_retained,
        },
    ]
    decision = (
        "GO_P46_MECHANISM_STRESS_GATE_MET"
        if all(bool(row["pass"]) for row in gate_rows)
        else "STOP_P46_MECHANISM_STRESS_GATE_NOT_MET"
    )

    STAGE.mkdir(parents=True, exist_ok=False)
    write_tsv_gz(STAGE / "main_grid_replicates.tsv.gz", main_rows)
    write_tsv_gz(STAGE / "main_grid_summary.tsv.gz", main_summary)
    write_tsv_gz(STAGE / "ablation_replicates.tsv.gz", ablation_rows)
    write_tsv_gz(STAGE / "ablation_summary.tsv.gz", ablation_summary)
    write_tsv_gz(STAGE / "null_replicates.tsv.gz", null_rows)
    write_tsv_gz(STAGE / "null_method_summary.tsv.gz", null_method_summary)
    write_tsv_gz(STAGE / "decision_gate.tsv.gz", gate_rows)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "public_method_name": "scRIVE",
        "evidence_type": "simulation_not_empirical_data",
        "main_scenarios": len(main_summary),
        "main_method_runs": len(main_rows),
        "ablation_method_runs": len(ablation_rows),
        "null_method_runs": len(null_rows),
        "clean_stratum_rare_difference": {
            "mean": clean_stats[0],
            "bootstrap_95_low": clean_stats[1],
            "bootstrap_95_high": clean_stats[2],
        },
        "pooled_donor_supported_scRIVE_minus_GlobalOnly": {
            "mean": donor_stats[0],
            "bootstrap_95_low": donor_stats[1],
            "bootstrap_95_high": donor_stats[2],
        },
        "null_rare_difference": {
            "mean": null_stats[0],
            "bootstrap_95_low": null_stats[1],
            "bootstrap_95_high": null_stats[2],
        },
        "minimum_scenario_mean_rare_difference": minimum_rare,
        "minimum_scenario_mean_common_difference": minimum_common,
        "all_sequence_certificates_pass": all_certificates,
        "all_runs_retained": all_runs_retained,
        "P42_method_lock_sha256": sha256(METHOD_LOCK),
        "method_lock_file_count": method_lock["locked_file_count"],
        "protocol_sha256": sha256(PROTOCOL),
        "registry_sha256": sha256(REGISTRY),
        "method_parameters_changed": False,
        "post_outcome_simulator_changes": False,
        "runtime_seconds": time.perf_counter() - started,
        "execution_workers": 4,
    }
    write_json(STAGE / "receipt.json", receipt)
    receipt["artifact_hashes"] = {
        path.relative_to(STAGE).as_posix(): sha256(path)
        for path in sorted(STAGE.rglob("*"))
        if path.is_file() and path.name != "receipt.json"
    }
    write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

