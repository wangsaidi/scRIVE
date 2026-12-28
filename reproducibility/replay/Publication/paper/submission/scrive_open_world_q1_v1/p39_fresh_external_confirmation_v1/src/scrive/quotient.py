"""Action-efficient scRIVE queue construction with a prefix certificate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Iterable, Mapping, Sequence

from .comparators import ComparatorPlan, build_ordering_comparator_plan
from .method import CapacityCertifiedReviewPlan, build_capacity_certified_review_plan
from .partition import ReviewAction, ReviewGroup


@dataclass(frozen=True)
class PrefixCoverageCertificate:
    base_group_count: int
    quotient_action_count: int
    verified_prefix_count: int
    all_prefixes_verified: bool
    base_order_sha256: str
    quotient_order_sha256: str


@dataclass(frozen=True)
class ActionEfficientReviewPlan:
    matching_plan: CapacityCertifiedReviewPlan
    facility_plan: ComparatorPlan
    actions: tuple[ReviewAction, ...]
    prefix_certificate: PrefixCoverageCertificate
    action_plan_sha256: str


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonicalize_groups(groups: Sequence[ReviewGroup]) -> tuple[ReviewGroup, ...]:
    """Return the unique graph-node order used by all downstream stages."""
    items = tuple(sorted(groups, key=lambda group: group.group_id))
    if len({group.group_id for group in items}) != len(items):
        raise ValueError("group identifiers must be unique")
    return items


def quotient_sequence(
    partition_actions: Sequence[ReviewAction],
    base_actions: Sequence[ReviewAction],
) -> tuple[tuple[ReviewAction, ...], PrefixCoverageCertificate]:
    """Order partition blocks by their earliest member in a singleton queue."""
    if any(action.group_count != 1 or len(action.group_ids) != 1 for action in base_actions):
        raise ValueError("the quotient base must be a singleton queue")
    base_groups = tuple(action.group_ids[0] for action in base_actions)
    if len(base_groups) != len(set(base_groups)):
        raise ValueError("the quotient base repeats a group")
    rank = {group_id: index for index, group_id in enumerate(base_groups)}

    partition_groups = tuple(
        group_id for action in partition_actions for group_id in action.group_ids
    )
    if len(partition_groups) != len(set(partition_groups)):
        raise ValueError("the partition repeats a group")
    if set(partition_groups) != set(base_groups):
        raise ValueError("the partition and base queue cover different groups")

    ordered = tuple(
        sorted(
            partition_actions,
            key=lambda action: (
                min(rank[group_id] for group_id in action.group_ids),
                max(rank[group_id] for group_id in action.group_ids),
                action.action_id,
            ),
        )
    )
    ranked = tuple(
        replace(action, action_rank=index)
        for index, action in enumerate(ordered, start=1)
    )

    covered: set[str] = set()
    for prefix, action in enumerate(ranked, start=1):
        covered.update(action.group_ids)
        required = set(base_groups[:prefix])
        if not required.issubset(covered):
            raise RuntimeError(f"quotient prefix certificate failed at k={prefix}")

    certificate = PrefixCoverageCertificate(
        base_group_count=len(base_groups),
        quotient_action_count=len(ranked),
        verified_prefix_count=len(ranked),
        all_prefixes_verified=True,
        base_order_sha256=_canonical_sha256(base_groups),
        quotient_order_sha256=_canonical_sha256(
            [action.group_ids for action in ranked]
        ),
    )
    return ranked, certificate


def build_action_efficient_review_plan(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    action_reduction_fraction: float = 0.15,
    minimum_affinity: float = 0.80,
    beam_width: int = 48,
    quality_integer_scale: int = 1_000_000,
    affinity_integer_scale: int = 1_000_000,
    time_limit_seconds_per_phase: float = 180.0,
) -> ActionEfficientReviewPlan:
    """Build the final scRIVE safe partition and anytime review sequence."""
    items = canonicalize_groups(groups)
    eligible = frozenset(str(value) for value in eligible_group_ids)
    matching = build_capacity_certified_review_plan(
        items,
        eligible,
        ontology_lift_by_group,
        action_reduction_fraction=action_reduction_fraction,
        minimum_affinity=minimum_affinity,
        beam_width=beam_width,
        quality_integer_scale=quality_integer_scale,
        affinity_integer_scale=affinity_integer_scale,
        time_limit_seconds_per_phase=time_limit_seconds_per_phase,
    )
    facility = build_ordering_comparator_plan(
        "FacilityLocation", items, eligible
    )
    actions, certificate = quotient_sequence(matching.actions, facility.actions)
    return ActionEfficientReviewPlan(
        matching_plan=matching,
        facility_plan=facility,
        actions=actions,
        prefix_certificate=certificate,
        action_plan_sha256=_canonical_sha256(
            [asdict(action) for action in actions]
        ),
    )
