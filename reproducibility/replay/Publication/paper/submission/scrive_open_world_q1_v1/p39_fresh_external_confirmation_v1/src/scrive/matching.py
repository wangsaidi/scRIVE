"""Sparse exact-K pair selection with three proven lexicographic MILP phases."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Mapping, Sequence

import networkx as nx
import numpy as np
from scipy import optimize, sparse

from .partition import RegionCandidate


MAX_EXACT_FLOAT_INTEGER = 2**53


@dataclass(frozen=True)
class SparseMilpPhase:
    phase_index: int
    objective_name: str
    objective_value: int
    solver_status: int
    solver_message: str
    solver_success: bool
    mip_gap: float | None
    mip_node_count: int | None
    elapsed_seconds: float


@dataclass(frozen=True)
class SparseExactKSolution:
    selected_regions: tuple[RegionCandidate, ...]
    target_pair_count: int
    achieved_pair_count: int
    maximum_pair_capacity: int
    capacity_margin: int
    total_cell_weighted_lift: int
    total_integer_group_quality: int
    total_integer_pair_affinity: int
    quality_integer_scale: int
    affinity_integer_scale: int
    real_vertex_count: int
    candidate_edge_count: int
    model_nonzero_count: int
    dummy_vertex_count: int
    dummy_edge_count: int
    phases: tuple[SparseMilpPhase, ...]
    all_phases_proven_optimal: bool
    exact_k_valid: bool
    vertex_disjoint: bool
    deterministic_integer_objectives: bool
    elapsed_seconds: float
    solution_sha256: str


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _integer_total_bound(values: Sequence[int], k: int) -> int:
    return int(sum(sorted((abs(int(value)) for value in values), reverse=True)[:k]))


def maximum_matching_capacity(
    region_candidates: Sequence[RegionCandidate],
    *,
    eligible_group_ids: Sequence[str],
) -> int:
    """Return the exact pair capacity of an outcome-blind candidate graph."""

    eligible = tuple(sorted(str(group_id) for group_id in eligible_group_ids))
    if len(eligible) != len(set(eligible)):
        raise ValueError("eligible group identifiers must be unique")
    eligible_set = set(eligible)
    graph = nx.Graph()
    graph.add_nodes_from(eligible)
    seen_pairs: set[tuple[str, str]] = set()
    for region in region_candidates:
        if region.packet_size != 2:
            raise ValueError("matching capacity accepts pair candidates only")
        pair = tuple(sorted(str(group_id) for group_id in region.group_ids))
        if not set(pair).issubset(eligible_set):
            raise ValueError("candidate contains a non-eligible group")
        if pair in seen_pairs:
            raise ValueError("multiple candidates represent the same pair")
        seen_pairs.add(pair)
        graph.add_edge(*pair)
    return len(nx.max_weight_matching(graph, maxcardinality=True))


def solve_sparse_exact_k_matching(
    region_candidates: Sequence[RegionCandidate],
    *,
    eligible_group_ids: Sequence[str],
    quality_by_group: Mapping[str, float],
    target_pair_count: int,
    lift_contribution_by_region_group: Mapping[str, Mapping[str, int]],
    quality_integer_scale: int = 1_000_000,
    affinity_integer_scale: int = 1_000_000,
    time_limit_seconds_per_phase: float = 180.0,
) -> SparseExactKSolution:
    """Solve the unchanged P32 objective without dense dummy augmentation."""

    started = time.perf_counter()
    regions = tuple(sorted(region_candidates, key=lambda item: item.region_id))
    eligible = tuple(sorted(str(group_id) for group_id in eligible_group_ids))
    eligible_set = set(eligible)
    if len(eligible) != len(eligible_set):
        raise ValueError("eligible group identifiers must be unique")
    if (
        isinstance(target_pair_count, bool)
        or int(target_pair_count) != target_pair_count
        or target_pair_count < 0
    ):
        raise ValueError("target_pair_count must be a non-negative integer")
    target_pair_count = int(target_pair_count)
    if 2 * target_pair_count > len(eligible):
        raise RuntimeError("exact-K demand exceeds the eligible vertex bound")
    for name, scale in (
        ("quality_integer_scale", quality_integer_scale),
        ("affinity_integer_scale", affinity_integer_scale),
    ):
        if isinstance(scale, bool) or int(scale) != scale or scale <= 0:
            raise ValueError(f"{name} must be a positive integer")
    quality_integer_scale = int(quality_integer_scale)
    affinity_integer_scale = int(affinity_integer_scale)
    if not np.isfinite(time_limit_seconds_per_phase) or time_limit_seconds_per_phase <= 0:
        raise ValueError("phase time limit must be finite and positive")
    if set(quality_by_group) != eligible_set:
        raise ValueError("quality values must cover every eligible group exactly")
    for group_id in eligible:
        quality = float(quality_by_group[group_id])
        if not np.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality values must be finite and lie in [0, 1]")
    if len({region.region_id for region in regions}) != len(regions):
        raise ValueError("candidate region identifiers must be unique")
    if set(lift_contribution_by_region_group) != {
        region.region_id for region in regions
    }:
        raise ValueError("lift contributions must cover every candidate exactly")

    pair_to_index: dict[tuple[str, str], int] = {}
    lift_values: list[int] = []
    quality_values: list[int] = []
    affinity_values: list[int] = []
    quality_int = {
        group_id: round(quality_integer_scale * float(quality_by_group[group_id]))
        for group_id in eligible
    }
    for index, region in enumerate(regions):
        if region.packet_size != 2:
            raise ValueError("sparse exact-K matching accepts pair candidates only")
        pair = tuple(sorted(str(group_id) for group_id in region.group_ids))
        if not set(pair).issubset(eligible_set):
            raise ValueError("candidate contains a non-eligible group")
        if pair in pair_to_index:
            raise ValueError("multiple candidates represent the same pair")
        pair_to_index[pair] = index
        contributions = lift_contribution_by_region_group[region.region_id]
        if set(contributions) != set(region.group_ids):
            raise ValueError("lift contributions must cover both pair members")
        current_lift = 0
        for value in contributions.values():
            if (
                isinstance(value, bool)
                or not np.isfinite(value)
                or int(value) != value
                or int(value) < 0
            ):
                raise ValueError("lift contributions must be non-negative integers")
            current_lift += int(value)
        lift_values.append(current_lift)
        quality_values.append(sum(quality_int[group_id] for group_id in pair))
        affinity_values.append(
            round(affinity_integer_scale * float(region.minimum_affinity))
        )

    maximum_capacity = maximum_matching_capacity(
        regions,
        eligible_group_ids=eligible,
    )
    if maximum_capacity < target_pair_count:
        raise RuntimeError(
            "pair graph fails the registered capacity certificate: "
            f"capacity={maximum_capacity}; target={target_pair_count}"
        )

    if target_pair_count == 0:
        payload = {
            "target_pair_count": 0,
            "selected_region_ids": [],
            "total_cell_weighted_lift": 0,
            "total_integer_group_quality": 0,
            "total_integer_pair_affinity": 0,
        }
        return SparseExactKSolution(
            selected_regions=(),
            target_pair_count=0,
            achieved_pair_count=0,
            maximum_pair_capacity=maximum_capacity,
            capacity_margin=maximum_capacity,
            total_cell_weighted_lift=0,
            total_integer_group_quality=0,
            total_integer_pair_affinity=0,
            quality_integer_scale=quality_integer_scale,
            affinity_integer_scale=affinity_integer_scale,
            real_vertex_count=len(eligible),
            candidate_edge_count=len(regions),
            model_nonzero_count=0,
            dummy_vertex_count=0,
            dummy_edge_count=0,
            phases=(),
            all_phases_proven_optimal=True,
            exact_k_valid=True,
            vertex_disjoint=True,
            deterministic_integer_objectives=True,
            elapsed_seconds=time.perf_counter() - started,
            solution_sha256=_canonical_sha256(payload),
        )

    for name, values in (
        ("lift", lift_values),
        ("quality", quality_values),
        ("affinity", affinity_values),
    ):
        if _integer_total_bound(values, target_pair_count) > MAX_EXACT_FLOAT_INTEGER:
            raise RuntimeError(f"{name} total exceeds exact binary64 integer range")

    group_index = {group_id: index for index, group_id in enumerate(eligible)}
    row_indices: list[int] = []
    column_indices: list[int] = []
    data: list[int] = []
    cardinality_row = len(eligible)
    for edge_index, pair in enumerate(sorted(pair_to_index, key=pair_to_index.get)):
        for group_id in pair:
            row_indices.append(group_index[group_id])
            column_indices.append(edge_index)
            data.append(1)
        row_indices.append(cardinality_row)
        column_indices.append(edge_index)
        data.append(1)
    base_matrix = sparse.coo_matrix(
        (data, (row_indices, column_indices)),
        shape=(len(eligible) + 1, len(regions)),
        dtype=np.float64,
    ).tocsr()
    matrices: list[sparse.csr_matrix] = [base_matrix]
    lower_bounds: list[np.ndarray] = [
        np.concatenate((np.zeros(len(eligible)), [target_pair_count])).astype(float)
    ]
    upper_bounds: list[np.ndarray] = [
        np.concatenate((np.ones(len(eligible)), [target_pair_count])).astype(float)
    ]
    objective_specs = (
        ("minimum_total_cell_weighted_ontology_lift", lift_values, 1.0),
        ("maximum_total_selected_group_quality", quality_values, -1.0),
        ("maximum_total_integer_pair_affinity", affinity_values, -1.0),
    )
    phases: list[SparseMilpPhase] = []
    final_x: np.ndarray | None = None
    integrality = np.ones(len(regions), dtype=np.uint8)
    variable_bounds = optimize.Bounds(0.0, 1.0)

    for phase_index, (objective_name, integer_values, sign) in enumerate(
        objective_specs, start=1
    ):
        matrix = sparse.vstack(matrices, format="csr")
        constraints = optimize.LinearConstraint(
            matrix, np.concatenate(lower_bounds), np.concatenate(upper_bounds)
        )
        coefficients = np.asarray(integer_values, dtype=np.float64)
        phase_started = time.perf_counter()
        result = optimize.milp(
            sign * coefficients,
            integrality=integrality,
            bounds=variable_bounds,
            constraints=constraints,
            options={
                "disp": False,
                "presolve": True,
                "time_limit": float(time_limit_seconds_per_phase),
                "mip_rel_gap": 0.0,
            },
        )
        phase_elapsed = time.perf_counter() - phase_started
        if result.status != 0 or not bool(result.success) or result.x is None:
            raise RuntimeError(
                f"{objective_name} failed proven optimality: "
                f"status={result.status}; message={result.message}"
            )
        rounded = np.rint(result.x)
        if float(np.max(np.abs(result.x - rounded))) > 1e-6:
            raise RuntimeError(f"{objective_name} returned non-integral variables")
        selected_mask = rounded.astype(np.int8)
        objective_value = int(
            sum(
                int(value)
                for value, selected in zip(integer_values, selected_mask, strict=True)
                if selected
            )
        )
        gap = getattr(result, "mip_gap", None)
        gap_value = None if gap is None else float(gap)
        if gap_value is not None and abs(gap_value) > 1e-12:
            raise RuntimeError(f"{objective_name} returned non-zero MIP gap")
        phases.append(
            SparseMilpPhase(
                phase_index=phase_index,
                objective_name=objective_name,
                objective_value=objective_value,
                solver_status=int(result.status),
                solver_message=str(result.message),
                solver_success=bool(result.success),
                mip_gap=gap_value,
                mip_node_count=(
                    None
                    if getattr(result, "mip_node_count", None) is None
                    else int(result.mip_node_count)
                ),
                elapsed_seconds=phase_elapsed,
            )
        )
        matrices.append(sparse.csr_matrix(coefficients.reshape(1, -1)))
        lower_bounds.append(np.asarray([objective_value], dtype=float))
        upper_bounds.append(np.asarray([objective_value], dtype=float))
        final_x = selected_mask

    if final_x is None:
        raise RuntimeError("no MILP phase executed")
    selected_indices = np.flatnonzero(final_x)
    selected = tuple(regions[int(index)] for index in selected_indices)
    selected_groups = [group_id for region in selected for group_id in region.group_ids]
    exact_k_valid = len(selected) == target_pair_count
    vertex_disjoint = len(selected_groups) == len(set(selected_groups))
    if not exact_k_valid or not vertex_disjoint:
        raise RuntimeError("returned solution violates exact-K matching constraints")
    totals = tuple(phase.objective_value for phase in phases)
    final_totals = (
        sum(lift_values[int(index)] for index in selected_indices),
        sum(quality_values[int(index)] for index in selected_indices),
        sum(affinity_values[int(index)] for index in selected_indices),
    )
    if final_totals != totals:
        raise RuntimeError(
            "final solution does not reproduce the fixed lexicographic objectives: "
            f"registered={totals}; observed={final_totals}"
        )
    payload = {
        "target_pair_count": target_pair_count,
        "selected_region_ids": [region.region_id for region in selected],
        "total_cell_weighted_lift": totals[0],
        "total_integer_group_quality": totals[1],
        "total_integer_pair_affinity": totals[2],
    }
    return SparseExactKSolution(
        selected_regions=selected,
        target_pair_count=target_pair_count,
        achieved_pair_count=len(selected),
        maximum_pair_capacity=maximum_capacity,
        capacity_margin=maximum_capacity - target_pair_count,
        total_cell_weighted_lift=totals[0],
        total_integer_group_quality=totals[1],
        total_integer_pair_affinity=totals[2],
        quality_integer_scale=quality_integer_scale,
        affinity_integer_scale=affinity_integer_scale,
        real_vertex_count=len(eligible),
        candidate_edge_count=len(regions),
        model_nonzero_count=int(base_matrix.nnz),
        dummy_vertex_count=0,
        dummy_edge_count=0,
        phases=tuple(phases),
        all_phases_proven_optimal=all(
            phase.solver_success
            and phase.solver_status == 0
            and (phase.mip_gap is None or abs(phase.mip_gap) <= 1e-12)
            for phase in phases
        ),
        exact_k_valid=exact_k_valid,
        vertex_disjoint=vertex_disjoint,
        deterministic_integer_objectives=True,
        elapsed_seconds=time.perf_counter() - started,
        solution_sha256=_canonical_sha256(payload),
    )
