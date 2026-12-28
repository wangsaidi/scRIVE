"""Action data structures and variable-granularity question choice."""

from __future__ import annotations

from dataclasses import dataclass
from math import log2
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class CandidateEvidence:
    candidate_id: str
    donor_id: str
    group_size: int
    anchor_id: str
    anchor_mass: float
    class_probabilities: tuple[float, ...]
    branch_probabilities: tuple[float, ...]
    unknown_probability: float
    rare_lineage_score: float
    novelty_score: float

    def __post_init__(self) -> None:
        if self.group_size < 1:
            raise ValueError("group_size must be positive.")
        bounded = (
            self.anchor_mass,
            self.unknown_probability,
            self.rare_lineage_score,
            self.novelty_score,
        )
        if any(not 0 <= value <= 1 for value in bounded):
            raise ValueError("Evidence scores must lie in [0, 1].")
        for probabilities in (self.class_probabilities, self.branch_probabilities):
            if any(value < 0 or value > 1 for value in probabilities):
                raise ValueError("Probabilities must lie in [0, 1].")


@dataclass(frozen=True)
class QuestionChoice:
    question_type: str
    anchor_id: str
    cost: float
    expected_information: float
    value_per_cost: float


@dataclass(frozen=True)
class Action:
    action_id: str
    candidate_id: str
    donor_id: str
    question_type: str
    anchor_id: str
    cost: float
    mass: float
    novelty: float
    information: float
    branch_probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.cost <= 0:
            raise ValueError("Action cost must be positive.")
        if self.mass < 0 or self.novelty < 0 or self.information < 0:
            raise ValueError("Action utility components must be non-negative.")
        if any(value < 0 or value > 1 for value in self.branch_probabilities):
            raise ValueError("Branch probabilities must lie in [0, 1].")


def _entropy(probabilities: tuple[float, ...]) -> float:
    values = np.asarray(probabilities, dtype=float)
    values = values[values > 0]
    total = float(values.sum())
    if total <= 0 or values.size <= 1:
        return 0.0
    values = values / total
    entropy = float(-(values * np.log2(values)).sum())
    return entropy / log2(values.size)


def choose_question(
    evidence: CandidateEvidence,
    *,
    costs: Mapping[str, float],
    value_weights: Mapping[str, float],
) -> QuestionChoice:
    """Choose one anchor-question action without access to hidden labels."""

    branch_count = max(1, len(evidence.branch_probabilities))
    class_count = max(1, len(evidence.class_probabilities))
    size_increment = float(costs["group_size_log2_increment"]) * log2(
        max(1, evidence.group_size)
    )
    branch_increment = float(costs["branch_count_log2_increment"]) * log2(branch_count + 1)

    branch_entropy = _entropy(evidence.branch_probabilities)
    class_entropy = _entropy(evidence.class_probabilities)
    unknown = evidence.unknown_probability
    rare = evidence.rare_lineage_score
    w_branch = float(value_weights["expected_branch_reduction"])
    w_unknown = float(value_weights["unknown_resolution"])
    w_rare = float(value_weights["rare_lineage_resolution"])

    definitions = {
        "lineage_confirm": (
            float(costs["lineage_confirm_base"]) + size_increment,
            w_branch * _entropy((evidence.anchor_mass, 1.0 - evidence.anchor_mass))
            + w_unknown
            * float(value_weights.get("lineage_unknown_resolution_multiplier", 0.35))
            * unknown
            + w_rare * rare * evidence.anchor_mass,
        ),
        "child_branch": (
            float(costs["child_branch_base"]) + branch_increment + size_increment,
            w_branch * branch_entropy
            + w_unknown
            * float(value_weights.get("child_unknown_resolution_multiplier", 0.75))
            * unknown
            + w_rare * rare,
        ),
        "fine_label": (
            float(costs["fine_label_base"])
            + float(costs["branch_count_log2_increment"]) * log2(class_count + 1)
            + size_increment,
            w_branch * class_entropy
            + w_unknown
            * min(
                1.0,
                float(value_weights.get("fine_unknown_resolution_multiplier", 1.5))
                * unknown,
            )
            + w_rare * rare,
        ),
    }
    ranked = []
    for question_type, (cost, information) in definitions.items():
        ranked.append((information / cost, information, -cost, question_type, cost))
    value_per_cost, information, _, question_type, cost = max(ranked)
    return QuestionChoice(
        question_type=question_type,
        anchor_id=evidence.anchor_id,
        cost=float(cost),
        expected_information=float(information),
        value_per_cost=float(value_per_cost),
    )

