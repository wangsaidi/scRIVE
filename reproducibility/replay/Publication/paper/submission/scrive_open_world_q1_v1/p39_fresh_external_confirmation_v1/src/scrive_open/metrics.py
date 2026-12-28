"""Cost-curve and group-level open-world metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score

from .actions import Action
from .candidates import CandidateGroup
from .ontology import CellOntology


@dataclass(frozen=True)
class TargetSpec:
    label: str
    status: str
    ontology_node: str
    lineage_anchor: str


@dataclass(frozen=True)
class DiscoveryResult:
    rd_aucc: float
    discovered_labels: tuple[str, ...]
    costs: tuple[float, ...]
    discovery_fraction: tuple[float, ...]
    donor_recall: Mapping[str, float]


def group_label_summary(
    groups: Sequence[CandidateGroup],
    query_labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(query_labels, dtype=str)
    dominant = []
    purity = []
    dominant_count = []
    for group in groups:
        values, counts = np.unique(labels[list(group.cell_indices)], return_counts=True)
        order = sorted(range(len(values)), key=lambda index: (-counts[index], values[index]))
        winner = order[0]
        dominant.append(values[winner])
        dominant_count.append(int(counts[winner]))
        purity.append(float(counts[winner] / group.size))
    return np.asarray(dominant), np.asarray(purity), np.asarray(dominant_count)


def action_discovers_target(
    action: Action,
    target: TargetSpec,
    ontology: CellOntology,
) -> bool:
    if target.status == "provisional_state":
        return ontology.is_descendant(target.lineage_anchor, action.anchor_id)
    if target.status in {"canonical_exact", "canonical_coarse", "set_valued"}:
        return action.question_type == "fine_label" and ontology.is_descendant(
            target.ontology_node,
            action.anchor_id,
        )
    return False


def rare_discovery_cost_curve(
    selected_indices: Sequence[int],
    actions: Sequence[Action],
    groups: Sequence[CandidateGroup],
    query_labels: Sequence[str],
    target_specs: Mapping[str, TargetSpec],
    ontology: CellOntology,
    *,
    max_budget: float,
    minimum_purity: float = 0.65,
    minimum_target_cells: int = 3,
) -> DiscoveryResult:
    dominant, purity, counts = group_label_summary(groups, query_labels)
    discovered: set[str] = set()
    costs = [0.0]
    values = [0.0]
    cumulative = 0.0
    donor_targets: dict[str, set[str]] = {}
    donor_discovered: dict[str, set[str]] = {}
    query_labels_array = np.asarray(query_labels, dtype=str)
    query_donors = {group.donor_id for group in groups}
    for donor_id in query_donors:
        donor_cells = [index for group in groups if group.donor_id == donor_id for index in group.cell_indices]
        donor_targets[donor_id] = set(query_labels_array[donor_cells]) & set(target_specs)
        donor_discovered[donor_id] = set()

    for index in selected_indices:
        action = actions[index]
        group = groups[index]
        cumulative += action.cost
        label = str(dominant[index])
        target = target_specs.get(label)
        if (
            target is not None
            and purity[index] >= minimum_purity
            and (counts[index] >= minimum_target_cells or group.size == 1)
            and action_discovers_target(action, target, ontology)
        ):
            discovered.add(label)
            donor_discovered[group.donor_id].add(label)
        costs.append(min(cumulative, max_budget))
        values.append(len(discovered) / max(1, len(target_specs)))
        if cumulative >= max_budget - 1e-12:
            break
    if costs[-1] < max_budget:
        costs.append(float(max_budget))
        values.append(values[-1])
    area = float(np.trapezoid(values, costs) / max(max_budget, 1e-12))
    donor_recall = {
        donor: (
            len(donor_discovered[donor] & donor_targets[donor]) / len(donor_targets[donor])
            if donor_targets[donor]
            else float("nan")
        )
        for donor in sorted(query_donors)
    }
    return DiscoveryResult(
        rd_aucc=area,
        discovered_labels=tuple(sorted(discovered)),
        costs=tuple(float(value) for value in costs),
        discovery_fraction=tuple(float(value) for value in values),
        donor_recall=donor_recall,
    )


def unknown_average_precision(
    scores: Sequence[float],
    groups: Sequence[CandidateGroup],
    query_labels: Sequence[str],
    target_labels: set[str],
) -> float:
    dominant, _, _ = group_label_summary(groups, query_labels)
    truth = np.asarray([label in target_labels for label in dominant], dtype=int)
    weights = np.asarray([group.size for group in groups], dtype=float)
    if truth.min() == truth.max():
        return float("nan")
    return float(average_precision_score(truth, np.asarray(scores, dtype=float), sample_weight=weights))

