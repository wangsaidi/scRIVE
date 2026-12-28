"""Deterministic donor-cluster bootstrap and multiplicity adjustment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from scrive_open.ontology import CellOntology

from .evaluation import (
    GroupOutcome,
    evaluate_action_queue,
    evaluate_pair_safety,
)
from .partition import ReviewAction


@dataclass(frozen=True)
class BootstrapContrast:
    estimate_a: float
    estimate_b: float
    difference: float
    confidence_interval_low: float
    confidence_interval_high: float
    two_sided_p_value: float
    replicates: tuple[float, ...]
    bootstrap_seed: int


@dataclass(frozen=True)
class BootstrapUpperLimit:
    estimate: float
    one_sided_upper_95: float
    replicates: tuple[float, ...]
    bootstrap_seed: int


def _validate_group_donors(
    outcomes: Sequence[GroupOutcome], group_to_donor: Mapping[str, str]
) -> tuple[str, ...]:
    group_ids = {outcome.group_id for outcome in outcomes}
    if set(group_to_donor) != group_ids:
        raise ValueError("group_to_donor must cover every outcome group exactly")
    donors = tuple(sorted({str(value) for value in group_to_donor.values()}))
    if len(donors) < 2:
        raise ValueError("donor-cluster bootstrap requires at least two donors")
    return donors


def _draw_group_weights(
    rng: np.random.Generator,
    donors: Sequence[str],
    group_to_donor: Mapping[str, str],
) -> dict[str, int]:
    sampled = rng.choice(np.asarray(donors, dtype=object), size=len(donors), replace=True)
    unique, counts = np.unique(sampled, return_counts=True)
    multiplicity = {
        str(donor): int(count) for donor, count in zip(unique, counts, strict=True)
    }
    return {
        group_id: multiplicity.get(str(donor), 0)
        for group_id, donor in group_to_donor.items()
    }


def donor_cluster_bootstrap_auc_contrast(
    actions_a: Sequence[ReviewAction],
    actions_b: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    group_to_donor: Mapping[str, str],
    *,
    primary_rare_labels: Sequence[str],
    common_labels: Sequence[str],
    directfine_action_count: int,
    budget_fractions: Sequence[float],
    replicates: int = 10_000,
    seed: int = 20261104,
) -> BootstrapContrast:
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    donors = _validate_group_donors(outcomes, group_to_donor)

    def metric(actions: Sequence[ReviewAction], weights: Mapping[str, int] | None) -> float:
        return evaluate_action_queue(
            actions,
            outcomes,
            primary_rare_labels=primary_rare_labels,
            common_labels=common_labels,
            directfine_action_count=directfine_action_count,
            budget_fractions=budget_fractions,
            group_weights=weights,
        ).macro_primary_rare_recall_auc

    estimate_a = metric(actions_a, None)
    estimate_b = metric(actions_b, None)
    rng = np.random.default_rng(seed)
    differences = np.empty(replicates, dtype=float)
    for index in range(replicates):
        weights = _draw_group_weights(rng, donors, group_to_donor)
        differences[index] = metric(actions_a, weights) - metric(actions_b, weights)
    low, high = np.quantile(differences, (0.025, 0.975), method="linear")
    lower_tail = (np.count_nonzero(differences <= 0.0) + 1) / (replicates + 1)
    upper_tail = (np.count_nonzero(differences >= 0.0) + 1) / (replicates + 1)
    p_value = min(1.0, 2.0 * min(lower_tail, upper_tail))
    return BootstrapContrast(
        estimate_a=estimate_a,
        estimate_b=estimate_b,
        difference=estimate_a - estimate_b,
        confidence_interval_low=float(low),
        confidence_interval_high=float(high),
        two_sided_p_value=float(p_value),
        replicates=tuple(map(float, differences)),
        bootstrap_seed=seed,
    )


def donor_cluster_bootstrap_safety_upper(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    group_to_donor: Mapping[str, str],
    *,
    label_to_ontology_node: Mapping[str, str],
    ontology: CellOntology,
    replicates: int = 10_000,
    seed: int = 20261104,
) -> BootstrapUpperLimit:
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    donors = _validate_group_donors(outcomes, group_to_donor)

    def metric(weights: Mapping[str, int] | None) -> float:
        safety = evaluate_pair_safety(
            actions,
            outcomes,
            label_to_ontology_node=label_to_ontology_node,
            ontology=ontology,
            group_weights=weights,
        )
        return safety.cell_weighted_noncompatible_pair_rate

    estimate = metric(None)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    for index in range(replicates):
        weights = _draw_group_weights(rng, donors, group_to_donor)
        values[index] = metric(weights)
    upper = np.quantile(values, 0.95, method="linear")
    return BootstrapUpperLimit(
        estimate=estimate,
        one_sided_upper_95=float(upper),
        replicates=tuple(map(float, values)),
        bootstrap_seed=seed,
    )


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    if not p_values:
        return {}
    for name, value in p_values.items():
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid P value for {name}: {value}")
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, value) in enumerate(ordered):
        current = min(1.0, (count - rank) * float(value))
        running = max(running, current)
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}
