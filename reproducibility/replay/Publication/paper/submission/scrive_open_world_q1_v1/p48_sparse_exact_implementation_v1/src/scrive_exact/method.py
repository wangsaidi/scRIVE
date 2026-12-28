"""Exact sparse computation of the locked scRIVE greedy queue."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from statistics import median
from typing import Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


NEIGHBOR_COUNT = 32
RARITY_EXPONENT = 0.0
GLOBAL_CLASS_WEIGHT = 0.30
DONOR_CLASS_WEIGHT = 0.20
FACILITY_WEIGHT = 0.50


@dataclass(frozen=True)
class ScriveCertificate:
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
class ScrivePlan:
    order_indices: tuple[int, ...]
    certificate: ScriveCertificate


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_sizes: Sequence[int | float] | np.ndarray,
    group_ids: Sequence[str],
    donor_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    values = np.asarray(probabilities, dtype=np.float64)
    sizes = np.asarray(group_sizes, dtype=np.float64)
    ids = tuple(map(str, group_ids))
    donors = tuple(map(str, donor_ids))
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("probabilities must be a nonempty matrix")
    if not (len(values) == len(sizes) == len(ids) == len(donors)):
        raise ValueError("probabilities, sizes, group IDs, and donors must align")
    if len(set(ids)) != len(ids) or any(not value for value in ids):
        raise ValueError("group IDs must be nonempty and unique")
    if any(not value for value in donors):
        raise ValueError("donor IDs must be nonempty")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("every probability row must have positive mass")
    values = values / totals
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("group sizes must be finite and positive")
    return values, sizes, ids, donors


def build_scrive_order(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_sizes: Sequence[int | float] | np.ndarray,
    group_ids: Sequence[str],
    donor_ids: Sequence[str],
) -> ScrivePlan:
    """Build the locked scRIVE queue without a dense similarity matrix."""

    values, sizes, ids, donors = _validated(
        probabilities, group_sizes, group_ids, donor_ids
    )
    canonical = np.asarray(sorted(range(len(ids)), key=lambda index: ids[index]))
    ordered_ids = tuple(ids[index] for index in canonical)
    values = values[canonical]
    sizes = sizes[canonical]
    donors = tuple(donors[index] for index in canonical)
    donor_levels = tuple(sorted(set(donors)))
    donor_lookup = {donor: index for index, donor in enumerate(donor_levels)}
    donor_indices = np.asarray([donor_lookup[donor] for donor in donors], dtype=int)

    roots = np.sqrt(values)
    neighbor_count = min(NEIGHBOR_COUNT, len(values))
    model = NearestNeighbors(
        n_neighbors=neighbor_count,
        metric="cosine",
        algorithm="brute",
    ).fit(roots)
    distances, neighbor_indices = model.kneighbors(roots, return_distance=True)
    neighbor_similarities = np.maximum(0.0, 1.0 - distances)

    query_mass = sizes @ values
    pseudocount = float(median(map(float, sizes)))
    class_weights = np.power(query_mass + pseudocount, -RARITY_EXPONENT)
    class_weights /= class_weights.sum()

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
    flat_neighbors = neighbor_indices.ravel()

    for _ in range(len(values)):
        sparse_contributions = np.maximum(
            neighbor_similarities - facility_coverage[:, None], 0.0
        )
        facility_gain = np.zeros(len(values), dtype=np.float64)
        np.add.at(facility_gain, flat_neighbors, sparse_contributions.ravel())
        facility_gain /= len(values)
        global_gain = (
            np.maximum(values - global_coverage[None, :], 0.0) @ class_weights
        )
        donor_gain = (
            np.maximum(values - donor_coverage[donor_indices], 0.0)
            @ class_weights
        ) / len(donor_levels)
        gains = (
            FACILITY_WEIGHT * facility_gain
            + GLOBAL_CLASS_WEIGHT * global_gain
            + DONOR_CLASS_WEIGHT * donor_gain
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

        chosen_similarity = np.max(
            np.where(neighbor_indices == chosen, neighbor_similarities, 0.0),
            axis=1,
        )
        facility_coverage = np.maximum(facility_coverage, chosen_similarity)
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
            "neighbor_count": NEIGHBOR_COUNT,
            "rarity_exponent": RARITY_EXPONENT,
            "global_class_weight": GLOBAL_CLASS_WEIGHT,
            "donor_class_weight": DONOR_CLASS_WEIGHT,
            "class_mass_pseudocount": pseudocount,
        }
    )
    certificate = ScriveCertificate(
        group_count=len(values),
        class_count=values.shape[1],
        donor_count=len(donor_levels),
        neighbor_count=neighbor_count,
        rarity_exponent=RARITY_EXPONENT,
        global_class_weight=GLOBAL_CLASS_WEIGHT,
        donor_class_weight=DONOR_CLASS_WEIGHT,
        facility_weight=FACILITY_WEIGHT,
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
        sequence_sha256=_canonical_sha256(output_ids),
    )
    if not (
        certificate.all_groups_emitted_once
        and certificate.objective_monotone
        and certificate.greedy_marginals_nonincreasing
    ):
        raise RuntimeError("sparse exact scRIVE certificate failed")
    return ScrivePlan(order_indices=output_indices, certificate=certificate)

