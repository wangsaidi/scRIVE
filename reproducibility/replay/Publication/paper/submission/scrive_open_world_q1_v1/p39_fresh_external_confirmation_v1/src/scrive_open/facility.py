"""Sparse candidate coverage graph and objective construction helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .actions import Action
from .candidates import CandidateGroup, candidate_centroids
from .objective import ObjectiveWeights, SubmodularObjective


def sparse_rbf_facility_rows(
    groups: Sequence[CandidateGroup],
    *,
    k: int = 32,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    centers = candidate_centroids(groups)
    if not len(centers):
        return tuple()
    neighbors = NearestNeighbors(
        n_neighbors=min(len(centers), max(1, int(k))),
        metric="euclidean",
        algorithm="auto",
    )
    neighbors.fit(centers)
    distances, indices = neighbors.kneighbors(centers, return_distance=True)
    positive = distances[distances > 0]
    sigma = float(np.median(positive)) if len(positive) else 1.0
    similarities = np.exp(-(distances**2) / (2.0 * max(sigma, 1e-8) ** 2))
    return tuple(
        (indices[row].astype(np.int64), similarities[row].astype(np.float64))
        for row in range(len(groups))
    )


def build_objective(
    groups: Sequence[CandidateGroup],
    actions: Sequence[Action],
    *,
    branch_weights: np.ndarray,
    weights: ObjectiveWeights,
    facility_k: int = 32,
    risk_floor: float = 0.05,
) -> SubmodularObjective:
    if len(groups) != len(actions):
        raise ValueError("Groups and actions must be aligned.")
    if risk_floor <= 0:
        raise ValueError("risk_floor must be positive.")
    donor_ids = tuple(sorted({group.donor_id for group in groups}))
    risk_weights = np.asarray(
        [group.size * (risk_floor + action.novelty) for group, action in zip(groups, actions)],
        dtype=float,
    )
    donor_totals = {
        donor_id: sum(
            risk_weights[index]
            for index, group in enumerate(groups)
            if group.donor_id == donor_id
        )
        for donor_id in donor_ids
    }
    universe_weights = np.asarray(
        [
            risk_weights[index] / donor_totals[group.donor_id] / len(donor_ids)
            for index, group in enumerate(groups)
        ],
        dtype=float,
    )
    donor_weights = np.full(len(donor_ids), 1.0 / len(donor_ids), dtype=float)
    donor_scales = np.asarray(
        [
            max(
                1e-6,
                np.median(
                    [action.mass for action in actions if action.donor_id == donor_id]
                ),
            )
            for donor_id in donor_ids
        ],
        dtype=float,
    )
    return SubmodularObjective(
        actions=actions,
        facility_rows=sparse_rbf_facility_rows(groups, k=facility_k),
        universe_weights=universe_weights,
        branch_weights=np.asarray(branch_weights, dtype=float),
        donor_ids=donor_ids,
        donor_weights=donor_weights,
        donor_scales=donor_scales,
        weights=weights,
    )

