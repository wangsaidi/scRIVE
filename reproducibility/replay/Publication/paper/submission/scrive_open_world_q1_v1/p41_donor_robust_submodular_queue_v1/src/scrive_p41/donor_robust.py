"""Deterministic donor-robust rarity-weighted submodular queue."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from statistics import median
from typing import Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class DonorRobustCertificate:
    group_count: int
    class_count: int
    donor_count: int
    neighbor_count: int
    rarity_exponent: float
    global_class_weight: float
    donor_class_weight: float
    facility_weight: float
    class_mass_pseudocount: float
    ordered_group_ids: tuple[str, ...]
    marginal_gains: tuple[float, ...]
    objective_values: tuple[float, ...]
    query_class_mass: tuple[float, ...]
    normalized_class_weights: tuple[float, ...]
    all_groups_emitted_once: bool
    objective_monotone: bool
    greedy_marginals_nonincreasing: bool
    input_sha256: str
    sequence_sha256: str


@dataclass(frozen=True)
class DonorRobustPlan:
    order_indices: tuple[int, ...]
    certificate: DonorRobustCertificate


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_inputs(
    probabilities: np.ndarray,
    group_sizes: np.ndarray,
    group_ids: tuple[str, ...],
    donor_ids: tuple[str, ...],
    *,
    neighbor_count: int,
    rarity_exponent: float,
    global_class_weight: float,
    donor_class_weight: float,
    pseudocount: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(probabilities, dtype=np.float64)
    sizes = np.asarray(group_sizes, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("probabilities must be a nonempty matrix")
    if not (
        len(values) == len(sizes) == len(group_ids) == len(donor_ids)
    ):
        raise ValueError("probabilities, sizes, group IDs, and donors must align")
    if len(set(group_ids)) != len(group_ids) or any(not value for value in group_ids):
        raise ValueError("group IDs must be nonempty and unique")
    if any(not value for value in donor_ids):
        raise ValueError("donor IDs must be nonempty")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("probabilities must be finite and nonnegative")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("every probability row must have positive mass")
    values = values / totals
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0.0):
        raise ValueError("group sizes must be finite and positive")
    if type(neighbor_count) is not int or neighbor_count <= 0:
        raise ValueError("neighbor_count must be a positive integer")
    if not np.isfinite(rarity_exponent) or rarity_exponent < 0.0:
        raise ValueError("rarity_exponent must be finite and nonnegative")
    weights = (global_class_weight, donor_class_weight)
    if any(not np.isfinite(value) or value < 0.0 for value in weights):
        raise ValueError("objective weights must be finite and nonnegative")
    if sum(weights) > 1.0 + 1e-12:
        raise ValueError("global and donor class weights must sum to at most one")
    if pseudocount is not None and (
        not np.isfinite(pseudocount) or pseudocount <= 0.0
    ):
        raise ValueError("pseudocount must be finite and positive")
    return values, sizes


def build_donor_robust_facility_order(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_sizes: Sequence[int | float] | np.ndarray,
    group_ids: Sequence[str],
    donor_ids: Sequence[str],
    *,
    neighbor_count: int = 32,
    rarity_exponent: float = 0.75,
    global_class_weight: float = 0.25,
    donor_class_weight: float = 0.10,
    class_mass_pseudocount: float | None = None,
) -> DonorRobustPlan:
    """Build a complete greedy queue with donor-stratified class coverage."""

    ids = tuple(map(str, group_ids))
    donors = tuple(map(str, donor_ids))
    values, sizes = _validate_inputs(
        np.asarray(probabilities),
        np.asarray(group_sizes),
        ids,
        donors,
        neighbor_count=neighbor_count,
        rarity_exponent=float(rarity_exponent),
        global_class_weight=float(global_class_weight),
        donor_class_weight=float(donor_class_weight),
        pseudocount=class_mass_pseudocount,
    )
    canonical = np.asarray(sorted(range(len(ids)), key=lambda index: ids[index]))
    ordered_ids = tuple(ids[index] for index in canonical)
    values = values[canonical]
    sizes = sizes[canonical]
    donors = tuple(donors[index] for index in canonical)
    donor_levels = tuple(sorted(set(donors)))
    donor_lookup = {donor: index for index, donor in enumerate(donor_levels)}
    donor_indices = np.asarray([donor_lookup[donor] for donor in donors], dtype=int)

    root_probabilities = np.sqrt(values)
    model = NearestNeighbors(
        n_neighbors=min(int(neighbor_count), len(values)),
        metric="cosine",
        algorithm="brute",
    ).fit(root_probabilities)
    distances, indices = model.kneighbors(root_probabilities, return_distance=True)
    similarity = np.zeros((len(values), len(values)), dtype=np.float64)
    for client in range(len(values)):
        similarity[client, indices[client]] = np.maximum(
            0.0, 1.0 - distances[client]
        )

    query_mass = sizes @ values
    pseudocount = (
        float(median(map(float, sizes)))
        if class_mass_pseudocount is None
        else float(class_mass_pseudocount)
    )
    class_weights = np.power(
        query_mass + pseudocount,
        -float(rarity_exponent),
    )
    class_weights /= class_weights.sum()

    global_weight = float(global_class_weight)
    donor_weight = float(donor_class_weight)
    facility_weight = 1.0 - global_weight - donor_weight
    facility_coverage = np.zeros(len(values), dtype=np.float64)
    global_coverage = np.zeros(values.shape[1], dtype=np.float64)
    donor_coverage = np.zeros(
        (len(donor_levels), values.shape[1]), dtype=np.float64
    )
    selected = np.zeros(len(values), dtype=bool)
    order: list[int] = []
    marginals: list[float] = []
    objectives: list[float] = []
    objective = 0.0
    for _ in range(len(values)):
        facility_gain = np.maximum(
            similarity - facility_coverage[:, None], 0.0
        ).sum(axis=0) / len(values)
        global_gain = (
            np.maximum(values - global_coverage[None, :], 0.0) @ class_weights
        )
        donor_gain = (
            np.maximum(values - donor_coverage[donor_indices], 0.0)
            @ class_weights
        ) / len(donor_levels)
        gains = (
            facility_weight * facility_gain
            + global_weight * global_gain
            + donor_weight * donor_gain
        )
        gains[selected] = -np.inf
        maximum = float(np.max(gains))
        ties = np.flatnonzero(np.abs(gains - maximum) <= 1e-12)
        chosen = int(ties[0])
        selected[chosen] = True
        order.append(chosen)
        marginals.append(maximum)
        objective += maximum
        objectives.append(objective)
        facility_coverage = np.maximum(facility_coverage, similarity[:, chosen])
        global_coverage = np.maximum(global_coverage, values[chosen])
        donor = donor_indices[chosen]
        donor_coverage[donor] = np.maximum(donor_coverage[donor], values[chosen])

    output_indices = tuple(int(canonical[index]) for index in order)
    output_ids = tuple(ids[index] for index in output_indices)
    monotone = all(
        objectives[index] + 1e-12 >= objectives[index - 1]
        for index in range(1, len(objectives))
    )
    diminishing = all(
        marginals[index] <= marginals[index - 1] + 1e-10
        for index in range(1, len(marginals))
    )
    input_hash = _canonical_sha256(
        {
            "group_ids": ordered_ids,
            "donor_ids": list(donors),
            "group_sizes": [float(value) for value in sizes],
            "probabilities": values.tolist(),
            "neighbor_count": int(neighbor_count),
            "rarity_exponent": float(rarity_exponent),
            "global_class_weight": global_weight,
            "donor_class_weight": donor_weight,
            "class_mass_pseudocount": pseudocount,
        }
    )
    sequence_hash = _canonical_sha256(output_ids)
    certificate = DonorRobustCertificate(
        group_count=len(values),
        class_count=values.shape[1],
        donor_count=len(donor_levels),
        neighbor_count=min(int(neighbor_count), len(values)),
        rarity_exponent=float(rarity_exponent),
        global_class_weight=global_weight,
        donor_class_weight=donor_weight,
        facility_weight=facility_weight,
        class_mass_pseudocount=pseudocount,
        ordered_group_ids=output_ids,
        marginal_gains=tuple(map(float, marginals)),
        objective_values=tuple(map(float, objectives)),
        query_class_mass=tuple(map(float, query_mass)),
        normalized_class_weights=tuple(map(float, class_weights)),
        all_groups_emitted_once=(
            len(output_ids) == len(set(output_ids)) == len(ids)
            and set(output_ids) == set(ids)
        ),
        objective_monotone=monotone,
        greedy_marginals_nonincreasing=diminishing,
        input_sha256=input_hash,
        sequence_sha256=sequence_hash,
    )
    if not (
        certificate.all_groups_emitted_once
        and certificate.objective_monotone
        and certificate.greedy_marginals_nonincreasing
    ):
        raise RuntimeError("donor-robust greedy certificate failed")
    return DonorRobustPlan(
        order_indices=output_indices,
        certificate=certificate,
    )
