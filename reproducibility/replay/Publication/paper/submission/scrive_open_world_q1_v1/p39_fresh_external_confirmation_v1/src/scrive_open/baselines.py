"""Shared-pool acquisition baselines for smoke tests and G0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .actions import Action, CandidateEvidence


@dataclass(frozen=True)
class RankedSelection:
    selected_indices: tuple[int, ...]
    total_cost: float


def select_by_score(
    actions: Sequence[Action],
    scores: np.ndarray,
    *,
    budget: float,
) -> RankedSelection:
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(actions):
        raise ValueError("One score is required per action.")
    ranked = sorted(
        range(len(actions)),
        key=lambda index: (
            -scores[index] / actions[index].cost,
            -scores[index],
            actions[index].action_id,
        ),
    )
    selected = []
    total_cost = 0.0
    for index in ranked:
        if total_cost + actions[index].cost <= budget + 1e-12:
            selected.append(index)
            total_cost += actions[index].cost
    return RankedSelection(tuple(selected), float(total_cost))


def random_scores(n_actions: int, *, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(int(n_actions))


def entropy_scores(evidence: Sequence[CandidateEvidence]) -> np.ndarray:
    output = []
    for item in evidence:
        probabilities = np.asarray(item.class_probabilities, dtype=float)
        probabilities = probabilities[probabilities > 0]
        entropy = float(-(probabilities * np.log(probabilities)).sum())
        output.append(entropy)
    return np.asarray(output, dtype=float)


def margin_scores(evidence: Sequence[CandidateEvidence]) -> np.ndarray:
    output = []
    for item in evidence:
        probabilities = np.sort(np.asarray(item.class_probabilities, dtype=float))[::-1]
        margin = probabilities[0] - probabilities[1] if len(probabilities) > 1 else probabilities[0]
        output.append(1.0 - margin)
    return np.asarray(output, dtype=float)


def novelty_scores(evidence: Sequence[CandidateEvidence]) -> np.ndarray:
    return np.asarray([item.novelty_score for item in evidence], dtype=float)


def farthest_first_selection(
    actions: Sequence[Action],
    centers: np.ndarray,
    reference_prototypes: np.ndarray,
    *,
    budget: float,
) -> RankedSelection:
    """Cost-aware CoreSet-style farthest-first traversal."""

    centers = np.asarray(centers, dtype=np.float32)
    prototypes = np.asarray(reference_prototypes, dtype=np.float32)
    if len(centers) != len(actions):
        raise ValueError("Centers and actions must be aligned.")
    reference_distance = np.min(
        np.linalg.norm(centers[:, None, :] - prototypes[None, :, :], axis=2),
        axis=1,
    )
    minimum_distance = reference_distance.copy()
    selected: list[int] = []
    remaining = set(range(len(actions)))
    total_cost = 0.0
    while remaining:
        feasible = [
            index
            for index in remaining
            if total_cost + actions[index].cost <= budget + 1e-12
        ]
        if not feasible:
            break
        feasible.sort(
            key=lambda index: (
                -minimum_distance[index] / actions[index].cost,
                actions[index].action_id,
            )
        )
        chosen = feasible[0]
        selected.append(chosen)
        remaining.remove(chosen)
        total_cost += actions[chosen].cost
        distance_to_chosen = np.linalg.norm(centers - centers[chosen], axis=1)
        minimum_distance = np.minimum(minimum_distance, distance_to_chosen)
    return RankedSelection(tuple(selected), float(total_cost))

