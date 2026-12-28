"""Deterministic shortlist rules for the P41 bounded development search."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence


_TOLERANCE = 1e-12


def _parameter_text(value: float) -> str:
    return f"{float(value):.3f}".replace("-", "m").replace(".", "p")


def candidate_id(beta: float, global_weight: float, donor_weight: float) -> str:
    return (
        f"beta_{_parameter_text(beta)}"
        f"__global_{_parameter_text(global_weight)}"
        f"__donor_{_parameter_text(donor_weight)}"
    )


@dataclass(frozen=True)
class DonorCandidateSummary:
    rarity_exponent: float
    global_class_weight: float
    donor_class_weight: float
    rare_differences: tuple[float, ...]
    common_differences: tuple[float, ...]

    def __post_init__(self) -> None:
        values = (
            self.rarity_exponent,
            self.global_class_weight,
            self.donor_class_weight,
            *self.rare_differences,
            *self.common_differences,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("candidate values must be finite")
        if not self.rare_differences or len(self.rare_differences) != len(
            self.common_differences
        ):
            raise ValueError("fold vectors must be nonempty and aligned")
        if self.rarity_exponent < 0.0:
            raise ValueError("rarity exponent must be nonnegative")
        if min(self.global_class_weight, self.donor_class_weight) < 0.0:
            raise ValueError("objective weights must be nonnegative")
        if self.global_class_weight + self.donor_class_weight > 1.0 + _TOLERANCE:
            raise ValueError("class weights must sum to at most one")

    @property
    def candidate_id(self) -> str:
        return candidate_id(
            self.rarity_exponent,
            self.global_class_weight,
            self.donor_class_weight,
        )

    @property
    def minimum_rare(self) -> float:
        return min(self.rare_differences)

    @property
    def minimum_common(self) -> float:
        return min(self.common_differences)

    @property
    def mean_rare(self) -> float:
        return sum(self.rare_differences) / len(self.rare_differences)

    @property
    def mean_common(self) -> float:
        return sum(self.common_differences) / len(self.common_differences)

    @property
    def fold_vector(self) -> tuple[float, ...]:
        return (*self.rare_differences, *self.common_differences)

    @property
    def meets_point_gates(self) -> bool:
        return self.minimum_rare >= -_TOLERANCE and self.minimum_common > -0.02


def dominates(left: DonorCandidateSummary, right: DonorCandidateSummary) -> bool:
    differences = tuple(
        left_value - right_value
        for left_value, right_value in zip(left.fold_vector, right.fold_vector)
    )
    return all(value >= -_TOLERANCE for value in differences) and any(
        value > _TOLERANCE for value in differences
    )


def pareto_frontier(
    candidates: Iterable[DonorCandidateSummary],
) -> tuple[DonorCandidateSummary, ...]:
    eligible = tuple(candidate for candidate in candidates if candidate.meets_point_gates)
    frontier = tuple(
        candidate
        for candidate in eligible
        if not any(
            other.candidate_id != candidate.candidate_id
            and dominates(other, candidate)
            for other in eligible
        )
    )
    return tuple(sorted(frontier, key=lambda value: value.candidate_id))


def _tie_key(candidate: DonorCandidateSummary) -> tuple[float, ...]:
    distance = (
        abs(candidate.rarity_exponent - 0.75)
        + abs(candidate.global_class_weight - 0.25)
        + abs(candidate.donor_class_weight - 0.10)
    )
    return (
        -distance,
        -candidate.rarity_exponent,
        -candidate.global_class_weight,
        -candidate.donor_class_weight,
    )


def _best(candidates: Sequence[DonorCandidateSummary], criterion):
    return max(candidates, key=lambda value: (criterion(value), *_tie_key(value)))


def _ideal_distance(
    candidate: DonorCandidateSummary,
    frontier: Sequence[DonorCandidateSummary],
) -> float:
    criteria = (
        lambda value: value.minimum_rare,
        lambda value: value.minimum_common,
        lambda value: value.mean_rare,
        lambda value: value.mean_common,
    )
    distance = 0.0
    for criterion in criteria:
        values = tuple(criterion(value) for value in frontier)
        span = max(values) - min(values)
        if span > _TOLERANCE:
            distance += ((max(values) - criterion(candidate)) / span) ** 2
    return distance


def shortlist_candidates(
    candidates: Iterable[DonorCandidateSummary], *, max_candidates: int = 5
) -> tuple[DonorCandidateSummary, ...]:
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    frontier = pareto_frontier(candidates)
    if not frontier:
        return ()
    selected: list[DonorCandidateSummary] = []

    def add(candidate: DonorCandidateSummary) -> None:
        if candidate.candidate_id not in {value.candidate_id for value in selected}:
            selected.append(candidate)

    for criterion in (
        lambda value: value.minimum_rare,
        lambda value: value.minimum_common,
        lambda value: value.mean_rare,
        lambda value: value.mean_common,
    ):
        add(_best(frontier, criterion))
        if len(selected) >= max_candidates:
            return tuple(selected)
    add(
        min(
            frontier,
            key=lambda value: (
                _ideal_distance(value, frontier),
                *(-item for item in _tie_key(value)),
            ),
        )
    )
    if len(selected) >= max_candidates:
        return tuple(selected)
    remaining = [
        candidate
        for candidate in frontier
        if candidate.candidate_id not in {value.candidate_id for value in selected}
    ]
    remaining.sort(
        key=lambda value: (
            min(value.minimum_rare, value.minimum_common + 0.02),
            value.mean_rare,
            value.mean_common,
            *_tie_key(value),
        ),
        reverse=True,
    )
    selected.extend(remaining[: max_candidates - len(selected)])
    return tuple(selected)
