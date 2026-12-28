"""The fixed-pool monotone submodular acquisition objective."""

from __future__ import annotations

from dataclasses import dataclass
from math import log1p
from typing import Iterable, Sequence

import numpy as np

from .actions import Action


@dataclass(frozen=True)
class ObjectiveWeights:
    facility_coverage: float
    ontology_branch_coverage: float
    donor_coverage: float
    novelty: float
    question_information: float

    def __post_init__(self) -> None:
        values = tuple(self.__dict__.values())
        if any(value < 0 for value in values):
            raise ValueError("Objective weights must be non-negative.")
        if sum(values) <= 0:
            raise ValueError("At least one objective weight must be positive.")


@dataclass
class ObjectiveState:
    selected: set[int]
    facility_max: np.ndarray
    branch_uncovered: np.ndarray
    donor_mass: np.ndarray
    value: float


class SubmodularObjective:
    """Sparse facility coverage plus branch, donor, and modular utility."""

    def __init__(
        self,
        *,
        actions: Sequence[Action],
        facility_rows: Sequence[tuple[np.ndarray, np.ndarray]],
        universe_weights: np.ndarray,
        branch_weights: np.ndarray,
        donor_ids: Sequence[str],
        donor_weights: np.ndarray,
        donor_scales: np.ndarray,
        weights: ObjectiveWeights,
    ) -> None:
        self.actions = tuple(actions)
        self.facility_rows = tuple(facility_rows)
        self.universe_weights = np.asarray(universe_weights, dtype=float)
        self.branch_weights = np.asarray(branch_weights, dtype=float)
        self.donor_ids = tuple(str(value) for value in donor_ids)
        self.donor_weights = np.asarray(donor_weights, dtype=float)
        self.donor_scales = np.asarray(donor_scales, dtype=float)
        self.weights = weights
        self._donor_index = {donor_id: idx for idx, donor_id in enumerate(self.donor_ids)}
        self._validate()

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    def _validate(self) -> None:
        if len(self.facility_rows) != len(self.actions):
            raise ValueError("One facility row is required per action.")
        if np.any(~np.isfinite(self.universe_weights)) or np.any(self.universe_weights < 0):
            raise ValueError("Universe weights must be finite and non-negative.")
        if np.any(~np.isfinite(self.branch_weights)) or np.any(self.branch_weights < 0):
            raise ValueError("Branch weights must be finite and non-negative.")
        if len(self.donor_ids) != len(self.donor_weights) or len(self.donor_ids) != len(self.donor_scales):
            raise ValueError("Donor arrays have inconsistent lengths.")
        if np.any(self.donor_weights < 0) or np.any(self.donor_scales <= 0):
            raise ValueError("Donor weights must be non-negative and scales positive.")
        for action, (indices, similarities) in zip(self.actions, self.facility_rows):
            indices = np.asarray(indices)
            similarities = np.asarray(similarities, dtype=float)
            if indices.ndim != 1 or similarities.ndim != 1 or len(indices) != len(similarities):
                raise ValueError("Facility rows must be aligned one-dimensional arrays.")
            if np.any(indices < 0) or np.any(indices >= len(self.universe_weights)):
                raise ValueError("Facility universe index out of range.")
            if np.any(~np.isfinite(similarities)) or np.any(similarities < 0):
                raise ValueError("Facility similarities must be finite and non-negative.")
            if len(action.branch_probabilities) != len(self.branch_weights):
                raise ValueError("Action branch vector has the wrong length.")
            if action.donor_id not in self._donor_index:
                raise ValueError(f"Unknown donor in action: {action.donor_id}")

    def empty_state(self) -> ObjectiveState:
        return ObjectiveState(
            selected=set(),
            facility_max=np.zeros_like(self.universe_weights),
            branch_uncovered=np.ones_like(self.branch_weights),
            donor_mass=np.zeros_like(self.donor_weights),
            value=0.0,
        )

    def marginal_gain(self, state: ObjectiveState, action_index: int) -> float:
        if action_index in state.selected:
            return 0.0
        action = self.actions[action_index]
        indices, similarities = self.facility_rows[action_index]
        indices = np.asarray(indices, dtype=int)
        similarities = np.asarray(similarities, dtype=float)
        facility_gain = float(
            np.dot(
                self.universe_weights[indices],
                np.maximum(similarities - state.facility_max[indices], 0.0),
            )
        )
        probabilities = np.asarray(action.branch_probabilities, dtype=float)
        branch_gain = float(
            np.dot(self.branch_weights, state.branch_uncovered * probabilities)
        )
        donor_index = self._donor_index[action.donor_id]
        old_mass = state.donor_mass[donor_index]
        scale = self.donor_scales[donor_index]
        donor_gain = float(
            self.donor_weights[donor_index]
            * (log1p((old_mass + action.mass) / scale) - log1p(old_mass / scale))
        )
        modular_gain = (
            self.weights.novelty * action.novelty
            + self.weights.question_information * action.information
        )
        gain = (
            self.weights.facility_coverage * facility_gain
            + self.weights.ontology_branch_coverage * branch_gain
            + self.weights.donor_coverage * donor_gain
            + modular_gain
        )
        if gain < -1e-12:
            raise ArithmeticError("A monotone objective produced a negative marginal gain.")
        return max(0.0, float(gain))

    def add(self, state: ObjectiveState, action_index: int) -> float:
        gain = self.marginal_gain(state, action_index)
        if action_index in state.selected:
            return 0.0
        action = self.actions[action_index]
        indices, similarities = self.facility_rows[action_index]
        indices = np.asarray(indices, dtype=int)
        similarities = np.asarray(similarities, dtype=float)
        state.facility_max[indices] = np.maximum(state.facility_max[indices], similarities)
        state.branch_uncovered *= 1.0 - np.asarray(action.branch_probabilities, dtype=float)
        state.donor_mass[self._donor_index[action.donor_id]] += action.mass
        state.selected.add(action_index)
        state.value += gain
        return gain

    def value(self, selected: Iterable[int]) -> float:
        state = self.empty_state()
        for action_index in sorted(set(int(value) for value in selected)):
            self.add(state, action_index)
        return float(state.value)

