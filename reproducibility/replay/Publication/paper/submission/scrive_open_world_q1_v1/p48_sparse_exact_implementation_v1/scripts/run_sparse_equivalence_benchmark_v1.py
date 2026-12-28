"""Verify sequence equivalence and benchmark sparse exact scRIVE."""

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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P34 = Q1_ROOT / "p34_clean_empirical_rebuild_v1"
P39 = Q1_ROOT / "p39_fresh_external_confirmation_v1"
P41 = Q1_ROOT / "p41_donor_robust_submodular_queue_v1"
P42 = Q1_ROOT / "p42_uniform_donor_robust_queue_v1"
P43 = Q1_ROOT / "p43_fresh_external_validation_oral_v1"
for candidate in (
    ROOT / "src",
    P42 / "src",
    P41 / "src",
    P39,
    P39 / "src",
):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scrive_exact import build_scrive_order as build_sparse_order  # noqa: E402
from scrive_p42.method import build_scrive_order as build_frozen_order  # noqa: E402


PROTOCOL = ROOT / "SPARSE_EXACT_PROTOCOL.md"
METHOD_LOCK = P42 / "locks" / "scrive_method_lock_v1.json"
OUTPUT = ROOT / "artifacts" / "sparse_equivalence_benchmark_v1"
STAGE = ROOT / "artifacts" / ".sparse_equivalence_benchmark_v1.staging"
P34_PLAN_ROOT = P34 / "data" / "selector_plans_v3_1"
P43_PLAN_ROOT = P43 / "data" / "selector_plans_v1"
REAL_UNITS = (
    ("C19_F1", "oral_atlas", P43_PLAN_ROOT / "C19_F1"),
    ("C19_F2", "oral_atlas", P43_PLAN_ROOT / "C19_F2"),
    ("C19_F3", "oral_atlas", P43_PLAN_ROOT / "C19_F3"),
    ("C19_F4", "oral_atlas", P43_PLAN_ROOT / "C19_F4"),
    ("C09", "adult_kidney", P34_PLAN_ROOT / "C09"),
    ("C11", "immune_atlas", P34_PLAN_ROOT / "C11"),
    ("C14", "skeletal_muscle", P34_PLAN_ROOT / "C14"),
    ("C17_F1", "adult_heart", P34_PLAN_ROOT / "C17_F1"),
    ("C17_F2", "adult_heart", P34_PLAN_ROOT / "C17_F2"),
    ("C17_F3", "adult_heart", P34_PLAN_ROOT / "C17_F3"),
    ("C17_F4", "adult_heart", P34_PLAN_ROOT / "C17_F4"),
)
BASE_SEED = 20261110
BENCHMARK_SIZES = (128, 256, 512, 768, 896)
BENCHMARK_REPLICATES = 3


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
    for relative, expected in lock["locked_file_hashes"].items():
        path = Q1_ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"method-locked file changed: {relative}")
    return lock


def stable_seed(*parts: object) -> int:
    text = "|".join(map(str, (BASE_SEED, *parts)))
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**32)


def load_real_input(root: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    groups = pd.read_csv(root / "group_evidence.tsv.gz", sep="\t")
    roots = np.load(root / "group_sqrt_probabilities.npy", allow_pickle=False)
    probabilities = np.square(np.asarray(roots, dtype=np.float64))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    sizes = groups["group_size"].to_numpy(dtype=np.int64)
    ids = tuple(groups["group_id"].astype(str))
    donors = tuple(groups["donor_id"].astype(str))
    if len(probabilities) != len(groups):
        raise RuntimeError(f"group input mismatch: {root}")
    return probabilities, sizes, ids, donors


def compare_plans(frozen: object, sparse_plan: object) -> dict[str, object]:
    frozen_marginal = np.asarray(frozen.certificate.marginal_gains)
    sparse_marginal = np.asarray(sparse_plan.certificate.marginal_gains)
    frozen_objective = np.asarray(frozen.certificate.objective_values)
    sparse_objective = np.asarray(sparse_plan.certificate.objective_values)
    return {
        "same_order_indices": frozen.order_indices == sparse_plan.order_indices,
        "same_ordered_group_ids": (
            frozen.certificate.ordered_group_ids
            == sparse_plan.certificate.ordered_group_ids
        ),
        "same_sequence_sha256": (
            frozen.certificate.sequence_sha256
            == sparse_plan.certificate.sequence_sha256
        ),
        "same_input_sha256": (
            frozen.certificate.input_sha256 == sparse_plan.certificate.input_sha256
        ),
        "maximum_absolute_marginal_difference": float(
            np.max(np.abs(frozen_marginal - sparse_marginal))
        ),
        "maximum_absolute_objective_difference": float(
            np.max(np.abs(frozen_objective - sparse_objective))
        ),
        "frozen_sequence_sha256": frozen.certificate.sequence_sha256,
        "sparse_sequence_sha256": sparse_plan.certificate.sequence_sha256,
        "sparse_complete": sparse_plan.certificate.all_groups_emitted_once,
        "sparse_monotone": sparse_plan.certificate.objective_monotone,
        "sparse_diminishing": sparse_plan.certificate.greedy_marginals_nonincreasing,
    }


def real_unit_worker(unit: str, dataset: str, root_text: str) -> dict[str, object]:
    root = Path(root_text)
    probabilities, sizes, ids, donors = load_real_input(root)
    frozen_started = time.perf_counter()
    frozen = build_frozen_order(probabilities, sizes, ids, donors)
    frozen_seconds = time.perf_counter() - frozen_started
    sparse_started = time.perf_counter()
    sparse_plan = build_sparse_order(probabilities, sizes, ids, donors)
    sparse_seconds = time.perf_counter() - sparse_started
    reverse = build_sparse_order(
        probabilities[::-1], sizes[::-1], tuple(reversed(ids)), tuple(reversed(donors))
    )
    reversed_ids = tuple(reversed(ids))
    reverse_ordered = tuple(reversed_ids[index] for index in reverse.order_indices)
    comparison = compare_plans(frozen, sparse_plan)
    return {
        "unit_id": unit,
        "dataset_id": dataset,
        "group_count": len(ids),
        "class_count": probabilities.shape[1],
        "donor_count": len(set(donors)),
        "frozen_seconds": frozen_seconds,
        "sparse_seconds": sparse_seconds,
        "speedup": frozen_seconds / sparse_seconds,
        "reverse_input_replay": (
            sparse_plan.certificate.ordered_group_ids == reverse_ordered
        ),
        **comparison,
    }


def generated_input(
    group_count: int, class_count: int, donor_count: int, replicate: int
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    rng = np.random.default_rng(
        stable_seed("generated", group_count, class_count, donor_count, replicate)
    )
    probabilities = rng.dirichlet(np.linspace(0.5, 1.5, class_count), size=group_count)
    sizes = rng.integers(5, 65, size=group_count, dtype=np.int64)
    raw_ids = [
        "R-"
        + hashlib.sha256(
            f"{group_count}|{class_count}|{donor_count}|{replicate}|{index}".encode()
        ).hexdigest()[:16]
        for index in range(group_count)
    ]
    rng.shuffle(raw_ids)
    donors = tuple(f"D{index % donor_count}" for index in rng.permutation(group_count))
    return probabilities, sizes, tuple(raw_ids), donors


def random_equivalence() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sizes = (16, 32, 64, 128)
    classes = (4, 8, 16)
    donors = (2, 4, 8)
    for replicate in range(100):
        group_count = sizes[replicate % len(sizes)]
        class_count = min(group_count, classes[(replicate // 4) % len(classes)])
        donor_count = min(group_count, donors[(replicate // 12) % len(donors)])
        values = generated_input(group_count, class_count, donor_count, replicate)
        frozen = build_frozen_order(*values)
        sparse_plan = build_sparse_order(*values)
        rows.append(
            {
                "replicate": replicate,
                "seed": stable_seed(
                    "generated", group_count, class_count, donor_count, replicate
                ),
                "group_count": group_count,
                "class_count": class_count,
                "donor_count": donor_count,
                **compare_plans(frozen, sparse_plan),
            }
        )
    return rows


def benchmark() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    warmup = generated_input(128, 24, 8, -1)
    build_frozen_order(*warmup)
    build_sparse_order(*warmup)
    rows: list[dict[str, object]] = []
    for group_count in BENCHMARK_SIZES:
        for replicate in range(BENCHMARK_REPLICATES):
            values = generated_input(group_count, 24, 8, 50_000 + replicate)
            started = time.perf_counter()
            frozen = build_frozen_order(*values)
            frozen_seconds = time.perf_counter() - started
            started = time.perf_counter()
            sparse_plan = build_sparse_order(*values)
            sparse_seconds = time.perf_counter() - started
            comparison = compare_plans(frozen, sparse_plan)
            rows.append(
                {
                    "group_count": group_count,
                    "class_count": 24,
                    "donor_count": 8,
                    "neighbor_count": min(32, group_count),
                    "replicate": replicate,
                    "seed": stable_seed("generated", group_count, 24, 8, 50_000 + replicate),
                    "frozen_seconds": frozen_seconds,
                    "sparse_seconds": sparse_seconds,
                    "speedup": frozen_seconds / sparse_seconds,
                    "equivalent_sequence": bool(comparison["same_sequence_sha256"]),
                    "maximum_absolute_marginal_difference": comparison[
                        "maximum_absolute_marginal_difference"
                    ],
                }
            )
    summary: list[dict[str, object]] = []
    for group_count in BENCHMARK_SIZES:
        current = [row for row in rows if row["group_count"] == group_count]
        summary.append(
            {
                "group_count": group_count,
                "replicates": len(current),
                "frozen_median_seconds": float(
                    np.median([row["frozen_seconds"] for row in current])
                ),
                "frozen_min_seconds": min(row["frozen_seconds"] for row in current),
                "frozen_max_seconds": max(row["frozen_seconds"] for row in current),
                "sparse_median_seconds": float(
                    np.median([row["sparse_seconds"] for row in current])
                ),
                "sparse_min_seconds": min(row["sparse_seconds"] for row in current),
                "sparse_max_seconds": max(row["sparse_seconds"] for row in current),
                "median_speedup": float(np.median([row["speedup"] for row in current])),
            }
        )
    return rows, summary


def memory_model() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group_count in BENCHMARK_SIZES:
        k = min(32, group_count)
        dense = 8 * group_count * group_count
        sparse_bytes = 16 * group_count * k
        rows.append(
            {
                "group_count": group_count,
                "neighbor_count": k,
                "dense_similarity_bytes": dense,
                "sparse_neighbor_bytes": sparse_bytes,
                "analytical_storage_reduction": dense / sparse_bytes,
            }
        )
    return rows


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("P48 output exists; refusing to overwrite")
    started = time.perf_counter()
    lock = verify_method_lock()

    real_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(real_unit_worker, unit, dataset, str(root)): unit
            for unit, dataset, root in REAL_UNITS
        }
        for future in as_completed(futures):
            real_rows.append(future.result())
    real_rows.sort(key=lambda row: row["unit_id"])
    random_rows = random_equivalence()

    equivalence_fields = (
        "same_order_indices",
        "same_ordered_group_ids",
        "same_sequence_sha256",
        "same_input_sha256",
        "sparse_complete",
        "sparse_monotone",
        "sparse_diminishing",
    )
    real_equivalent = all(
        all(bool(row[field]) for field in equivalence_fields)
        and bool(row["reverse_input_replay"])
        and float(row["maximum_absolute_marginal_difference"]) <= 1e-10
        and float(row["maximum_absolute_objective_difference"]) <= 1e-10
        for row in real_rows
    )
    random_equivalent = all(
        all(bool(row[field]) for field in equivalence_fields)
        and float(row["maximum_absolute_marginal_difference"]) <= 1e-10
        and float(row["maximum_absolute_objective_difference"]) <= 1e-10
        for row in random_rows
    )
    if not (real_equivalent and random_equivalent):
        benchmark_rows: list[dict[str, object]] = []
        benchmark_summary: list[dict[str, object]] = []
        memory_rows = memory_model()
        decision = "REJECT_P48_SPARSE_IMPLEMENTATION_EQUIVALENCE_FAILED"
    else:
        benchmark_rows, benchmark_summary = benchmark()
        memory_rows = memory_model()
        benchmark_equivalent = all(row["equivalent_sequence"] for row in benchmark_rows)
        decision = (
            "GO_P48_SPARSE_EXACT_IMPLEMENTATION"
            if benchmark_equivalent
            else "REJECT_P48_SPARSE_IMPLEMENTATION_BENCHMARK_EQUIVALENCE_FAILED"
        )

    STAGE.mkdir(parents=True, exist_ok=False)
    write_tsv_gz(STAGE / "real_unit_equivalence.tsv.gz", real_rows)
    write_tsv_gz(STAGE / "random_equivalence.tsv.gz", random_rows)
    write_tsv_gz(STAGE / "memory_model.tsv.gz", memory_rows)
    if benchmark_rows:
        write_tsv_gz(STAGE / "runtime_replicates.tsv.gz", benchmark_rows)
        write_tsv_gz(STAGE / "runtime_summary.tsv.gz", benchmark_summary)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "public_method_name": "scRIVE",
        "implementation_change_only": True,
        "method_parameters_changed": False,
        "real_unit_count": len(real_rows),
        "random_equivalence_instances": len(random_rows),
        "real_unit_equivalence_pass": real_equivalent,
        "random_equivalence_pass": random_equivalent,
        "maximum_real_marginal_difference": max(
            float(row["maximum_absolute_marginal_difference"]) for row in real_rows
        ),
        "maximum_random_marginal_difference": max(
            float(row["maximum_absolute_marginal_difference"]) for row in random_rows
        ),
        "method_lock_sha256": sha256(METHOD_LOCK),
        "method_lock_file_count": lock["locked_file_count"],
        "protocol_sha256": sha256(PROTOCOL),
        "sparse_implementation_sha256": sha256(
            ROOT / "src" / "scrive_exact" / "method.py"
        ),
        "runtime_seconds": time.perf_counter() - started,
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

