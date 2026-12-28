"""Post-release outcome metrics for frozen scRIVE and comparator action plans."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, log
from typing import Iterable, Mapping, Sequence

import numpy as np

from scrive_open.ontology import CellOntology

from .partition import ReviewAction


DEFAULT_EXCLUDED_LABELS = frozenset(
    {
        "",
        "unknown",
        "unassigned",
        "doublet",
        "low quality",
        "low_quality",
        "nan",
        "none",
    }
)


@dataclass(frozen=True)
class LabelEligibilityRecord:
    label: str
    cell_count: int
    prevalence: float
    donor_count: int
    recurrent_donor_count: int
    primary_rare: bool
    secondary_rare: bool
    common_state: bool
    excluded: bool


@dataclass(frozen=True)
class LabelEligibility:
    primary_rare_labels: tuple[str, ...]
    secondary_rare_labels: tuple[str, ...]
    common_labels: tuple[str, ...]
    records: tuple[LabelEligibilityRecord, ...]


@dataclass(frozen=True)
class GroupOutcome:
    group_id: str
    label_counts: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if not self.group_id:
            raise ValueError("group_id must be non-empty")
        labels = [label for label, _ in self.label_counts]
        if len(labels) != len(set(labels)):
            raise ValueError("group outcome labels must be unique")
        if any(not label or count <= 0 for label, count in self.label_counts):
            raise ValueError("group outcome counts must be positive")

    @property
    def total_cells(self) -> int:
        return int(sum(count for _, count in self.label_counts))

    @property
    def dominant_label(self) -> str:
        return min(self.label_counts, key=lambda value: (-value[1], value[0]))[0]


@dataclass(frozen=True)
class QueueOutcomeMetrics:
    budget_fractions: tuple[float, ...]
    budget_actions: tuple[int, ...]
    primary_rare_recall: tuple[float, ...]
    common_recall: tuple[float, ...]
    rare_cell_recall: tuple[float, ...]
    rare_cell_enrichment: tuple[float, ...]
    macro_primary_rare_recall_auc: float
    macro_common_recall_auc: float
    normalized_actions_to_resolution: tuple[tuple[str, float | None], ...]
    cell_weighted_action_purity: float
    cell_weighted_action_normalized_entropy: float


@dataclass(frozen=True)
class PairSafetyMetrics:
    pair_count: int
    evaluable_pair_count: int
    incompatible_pair_count: int
    indeterminate_pair_count: int
    cell_weighted_noncompatible_pair_rate: float
    cell_weighted_outcome_incompatible_pair_rate: float
    cell_weighted_indeterminate_pair_rate: float


def classify_query_labels(
    labels: Sequence[str],
    donors: Sequence[str],
    *,
    technical_labels: Iterable[str] = (),
    primary_minimum_prevalence: float = 0.0005,
    primary_maximum_prevalence: float = 0.02,
    primary_minimum_cells: int = 30,
    primary_minimum_donors: int = 3,
    primary_minimum_recurrent_donors: int = 2,
    minimum_cells_per_recurrent_donor: int = 5,
    secondary_minimum_prevalence: float = 0.0002,
    secondary_maximum_prevalence: float = 0.02,
    secondary_minimum_cells: int = 20,
) -> LabelEligibility:
    if len(labels) != len(donors) or not labels:
        raise ValueError("labels and donors must be non-empty and aligned")
    normalized = [str(label).strip() for label in labels]
    donor_values = [str(donor).strip() for donor in donors]
    excluded = DEFAULT_EXCLUDED_LABELS | {
        str(value).strip().casefold() for value in technical_labels
    }
    counts = Counter(normalized)
    donor_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for label, donor in zip(normalized, donor_values, strict=True):
        donor_counts[label][donor] += 1
    total = len(normalized)
    records: list[LabelEligibilityRecord] = []
    for label in sorted(counts):
        cell_count = int(counts[label])
        prevalence = cell_count / total
        current = donor_counts[label]
        recurrent = sum(
            count >= minimum_cells_per_recurrent_donor for count in current.values()
        )
        is_excluded = label.casefold() in excluded
        primary = (
            not is_excluded
            and primary_minimum_prevalence <= prevalence <= primary_maximum_prevalence
            and cell_count >= primary_minimum_cells
            and len(current) >= primary_minimum_donors
            and recurrent >= primary_minimum_recurrent_donors
        )
        secondary = (
            not is_excluded
            and secondary_minimum_prevalence <= prevalence <= secondary_maximum_prevalence
            and cell_count >= secondary_minimum_cells
        )
        records.append(
            LabelEligibilityRecord(
                label=label,
                cell_count=cell_count,
                prevalence=prevalence,
                donor_count=len(current),
                recurrent_donor_count=recurrent,
                primary_rare=primary,
                secondary_rare=secondary,
                common_state=not is_excluded and prevalence > primary_maximum_prevalence,
                excluded=is_excluded,
            )
        )
    return LabelEligibility(
        primary_rare_labels=tuple(
            record.label for record in records if record.primary_rare
        ),
        secondary_rare_labels=tuple(
            record.label for record in records if record.secondary_rare
        ),
        common_labels=tuple(record.label for record in records if record.common_state),
        records=tuple(records),
    )


def _outcome_lookup(
    actions: Sequence[ReviewAction], outcomes: Sequence[GroupOutcome]
) -> dict[str, GroupOutcome]:
    lookup = {outcome.group_id: outcome for outcome in outcomes}
    if len(lookup) != len(outcomes):
        raise ValueError("group outcomes must have unique identifiers")
    emitted = [group_id for action in actions for group_id in action.group_ids]
    if len(emitted) != len(set(emitted)):
        raise ValueError("action plan contains a duplicated group")
    if set(emitted) != set(lookup):
        raise ValueError("action plan and group outcomes must cover the same groups")
    return lookup


def _aggregate_action(
    action: ReviewAction,
    lookup: Mapping[str, GroupOutcome],
    group_weights: Mapping[str, int],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for group_id in action.group_ids:
        weight = group_weights[group_id]
        counts.update(
            {label: count * weight for label, count in lookup[group_id].label_counts}
        )
    return counts


def _resolved(counts: Mapping[str, int], label: str) -> bool:
    total = sum(counts.values())
    count = int(counts.get(label, 0))
    return count >= 5 and total > 0 and count / total >= 0.50


def _normalized_auc(
    budgets: Sequence[float], values: Sequence[float]
) -> float:
    if not budgets:
        raise ValueError("at least one budget is required")
    x = np.asarray((0.0, *budgets), dtype=float)
    y = np.asarray((0.0, *values), dtype=float)
    return float(np.trapezoid(y, x) / x[-1])


def evaluate_action_queue(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    *,
    primary_rare_labels: Iterable[str],
    common_labels: Iterable[str],
    directfine_action_count: int,
    budget_fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80),
    group_weights: Mapping[str, int] | None = None,
) -> QueueOutcomeMetrics:
    if directfine_action_count <= 0:
        raise ValueError("directfine_action_count must be positive")
    budgets = tuple(float(value) for value in budget_fractions)
    if not budgets or any(not 0.0 < value <= 1.0 for value in budgets):
        raise ValueError("budget fractions must lie in (0, 1]")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("budget fractions must be unique and increasing")
    lookup = _outcome_lookup(actions, outcomes)
    weights = (
        {group_id: 1 for group_id in lookup}
        if group_weights is None
        else {str(group_id): value for group_id, value in group_weights.items()}
    )
    if set(weights) != set(lookup):
        raise ValueError("group weights must cover every group exactly")
    if any(
        isinstance(value, bool) or int(value) != value or int(value) < 0
        for value in weights.values()
    ):
        raise ValueError("group weights must be non-negative integers")
    weights = {group_id: int(value) for group_id, value in weights.items()}
    action_counts = tuple(
        _aggregate_action(action, lookup, weights) for action in actions
    )
    rare = tuple(sorted(set(map(str, primary_rare_labels))))
    common = tuple(sorted(set(map(str, common_labels))))
    if not rare:
        raise ValueError("primary rare-label set is empty")
    action_budgets = tuple(
        min(len(actions), max(1, ceil(value * directfine_action_count)))
        for value in budgets
    )
    rare_recall: list[float] = []
    common_recall: list[float] = []
    rare_cell_recall: list[float] = []
    rare_enrichment: list[float] = []
    total_rare_cells = sum(
        count * weights[outcome.group_id]
        for outcome in outcomes
        for label, count in outcome.label_counts
        if label in rare
    )
    total_cells = sum(
        outcome.total_cells * weights[outcome.group_id] for outcome in outcomes
    )
    query_rare_fraction = total_rare_cells / total_cells if total_cells else 0.0
    first_resolution: dict[str, int | None] = {label: None for label in rare}
    for rank, counts in enumerate(action_counts, start=1):
        for label in rare:
            if first_resolution[label] is None and _resolved(counts, label):
                first_resolution[label] = rank
    for budget in action_budgets:
        reviewed = action_counts[:budget]
        resolved_rare = {
            label for label in rare if any(_resolved(counts, label) for counts in reviewed)
        }
        resolved_common = {
            label
            for label in common
            if any(_resolved(counts, label) for counts in reviewed)
        }
        rare_recall.append(len(resolved_rare) / len(rare))
        common_recall.append(
            1.0 if not common else len(resolved_common) / len(common)
        )
        resolved_rare_cells = sum(
            counts.get(label, 0)
            for counts in reviewed
            for label in resolved_rare
            if _resolved(counts, label)
        )
        rare_cell_recall.append(
            0.0 if not total_rare_cells else resolved_rare_cells / total_rare_cells
        )
        reviewed_cells = sum(sum(counts.values()) for counts in reviewed)
        reviewed_rare_cells = sum(
            counts.get(label, 0) for counts in reviewed for label in rare
        )
        reviewed_fraction = (
            0.0 if not reviewed_cells else reviewed_rare_cells / reviewed_cells
        )
        rare_enrichment.append(
            0.0 if query_rare_fraction == 0.0 else reviewed_fraction / query_rare_fraction
        )

    weighted_purity = 0.0
    weighted_entropy = 0.0
    action_cells = 0
    for counts in action_counts:
        total = sum(counts.values())
        if total <= 0:
            continue
        probabilities = np.asarray(tuple(counts.values()), dtype=float) / total
        purity = float(np.max(probabilities))
        entropy = -float(np.sum(probabilities * np.log(probabilities)))
        normalized_entropy = 0.0 if len(probabilities) == 1 else entropy / log(len(probabilities))
        weighted_purity += total * purity
        weighted_entropy += total * normalized_entropy
        action_cells += total
    return QueueOutcomeMetrics(
        budget_fractions=budgets,
        budget_actions=action_budgets,
        primary_rare_recall=tuple(rare_recall),
        common_recall=tuple(common_recall),
        rare_cell_recall=tuple(rare_cell_recall),
        rare_cell_enrichment=tuple(rare_enrichment),
        macro_primary_rare_recall_auc=_normalized_auc(budgets, rare_recall),
        macro_common_recall_auc=_normalized_auc(budgets, common_recall),
        normalized_actions_to_resolution=tuple(
            (
                label,
                None
                if first_resolution[label] is None
                else first_resolution[label] / directfine_action_count,
            )
            for label in rare
        ),
        cell_weighted_action_purity=(
            float("nan") if not action_cells else weighted_purity / action_cells
        ),
        cell_weighted_action_normalized_entropy=(
            float("nan") if not action_cells else weighted_entropy / action_cells
        ),
    )


def evaluate_pair_safety(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    *,
    label_to_ontology_node: Mapping[str, str],
    ontology: CellOntology,
    group_weights: Mapping[str, int] | None = None,
) -> PairSafetyMetrics:
    lookup = _outcome_lookup(actions, outcomes)
    weights = (
        {group_id: 1 for group_id in lookup}
        if group_weights is None
        else {str(group_id): value for group_id, value in group_weights.items()}
    )
    if set(weights) != set(lookup):
        raise ValueError("group weights must cover every group exactly")
    if any(
        isinstance(value, bool) or int(value) != value or int(value) < 0
        for value in weights.values()
    ):
        raise ValueError("group weights must be non-negative integers")
    weights = {group_id: int(value) for group_id, value in weights.items()}
    pair_actions = tuple(action for action in actions if action.action_type == "pair")
    incompatible_weight = 0
    indeterminate_weight = 0
    pair_weights = {
        action.action_id: action.cell_count
        * min(weights[group_id] for group_id in action.group_ids)
        for action in pair_actions
    }
    total_weight = sum(pair_weights.values())
    incompatible_count = 0
    indeterminate_count = 0
    evaluable = 0
    for action in pair_actions:
        if len(action.group_ids) != 2:
            raise ValueError("pair action must contain exactly two groups")
        action_weight = pair_weights[action.action_id]
        if action_weight == 0:
            continue
        labels = tuple(lookup[group_id].dominant_label for group_id in action.group_ids)
        nodes = tuple(label_to_ontology_node.get(label) for label in labels)
        if any(node is None for node in nodes):
            indeterminate_count += 1
            indeterminate_weight += action_weight
            continue
        evaluable += 1
        compatible = labels[0] == labels[1] or all(
            ontology.is_descendant(str(node), action.ontology_anchor)
            for node in nodes
        )
        if not compatible:
            incompatible_count += 1
            incompatible_weight += action_weight
    return PairSafetyMetrics(
        pair_count=len(pair_actions),
        evaluable_pair_count=evaluable,
        incompatible_pair_count=incompatible_count,
        indeterminate_pair_count=indeterminate_count,
        cell_weighted_noncompatible_pair_rate=(
            0.0
            if not total_weight
            else (incompatible_weight + indeterminate_weight) / total_weight
        ),
        cell_weighted_outcome_incompatible_pair_rate=(
            0.0 if not total_weight else incompatible_weight / total_weight
        ),
        cell_weighted_indeterminate_pair_rate=(
            0.0 if not total_weight else indeterminate_weight / total_weight
        ),
    )
