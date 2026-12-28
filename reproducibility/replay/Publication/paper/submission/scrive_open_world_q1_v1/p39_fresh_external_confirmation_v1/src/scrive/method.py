"""Public scRIVE capacity-certified, complete-coverage plan construction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import ceil, isclose
from typing import Iterable, Mapping, Sequence

import numpy as np

from .matching import (
    SparseExactKSolution,
    SparseMilpPhase,
    maximum_matching_capacity,
    solve_sparse_exact_k_matching,
)
from .partition import RegionCandidate, ReviewAction, ReviewGroup, build_region_pool


@dataclass(frozen=True)
class CapacityCertifiedReviewPlan:
    selected_pairs: tuple[RegionCandidate, ...]
    actions: tuple[ReviewAction, ...]
    phases: tuple[SparseMilpPhase, ...]
    all_group_count: int
    eligible_group_count: int
    forced_group_count: int
    requested_pair_count: int
    certified_pair_count: int
    target_pair_count: int
    achieved_pair_count: int
    maximum_pair_capacity: int
    capacity_margin: int
    candidate_edge_count: int
    initial_beam_width: int
    final_beam_width: int
    complete_safe_graph_enumerated: bool
    applicability_status: str
    capacity_limited: bool
    target_attainment_fraction: float
    pair_action_count: int
    singleton_action_count: int
    total_action_count: int
    directfine_action_count: int
    action_reduction_fraction: float
    total_cell_weighted_ontology_lift: int
    total_integer_group_quality: int
    total_integer_pair_affinity: int
    all_phases_proven_optimal: bool
    complete_coverage: bool
    no_duplicate_group: bool
    forced_groups_singleton: bool
    candidate_pool_sha256: str
    selected_pairs_sha256: str
    action_plan_sha256: str


# Compatibility alias for callers of the frozen pre-P36 API.
ExactKReviewPlan = CapacityCertifiedReviewPlan


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _singleton_action_id(group_id: str) -> str:
    return f"SG-{hashlib.sha256(group_id.encode('utf-8')).hexdigest()[:20]}"


def _validate_probability_geometry(groups: Sequence[ReviewGroup]) -> None:
    for group in groups:
        values = np.asarray(group.representation, dtype=float)
        if np.any(values < 0.0):
            raise ValueError("pair representations must be non-negative square roots")
        if not isclose(float(np.linalg.norm(values)), 1.0, rel_tol=0.0, abs_tol=1e-5):
            raise ValueError("pair representations must have unit L2 norm")


def build_actions_from_selected_pairs(
    groups: Sequence[ReviewGroup],
    eligible: frozenset[str],
    selected_pairs: Sequence[RegionCandidate],
) -> tuple[ReviewAction, ...]:
    group_by_id = {group.group_id: group for group in groups}
    covered = {
        group_id
        for pair in selected_pairs
        for group_id in pair.group_ids
    }
    payloads: list[dict[str, object]] = []
    for pair in selected_pairs:
        members = [group_by_id[group_id] for group_id in pair.group_ids]
        payloads.append(
            {
                "action_id": pair.region_id,
                "action_type": "pair",
                "group_ids": pair.group_ids,
                "donor_ids": pair.donor_ids,
                "ontology_anchor": pair.ontology_anchor,
                "proposed_node": pair.proposed_node,
                "group_count": 2,
                "cell_count": int(sum(group.group_size for group in members)),
                "minimum_affinity": pair.minimum_affinity,
                "mean_affinity": pair.mean_affinity,
                "mean_quality": pair.mean_quality,
                "mean_stability": pair.mean_stability,
                "review_priority": pair.mean_review_priority,
                "forced_individual": False,
            }
        )
    for group_id in sorted(set(group_by_id).difference(covered)):
        group = group_by_id[group_id]
        payloads.append(
            {
                "action_id": _singleton_action_id(group_id),
                "action_type": "singleton",
                "group_ids": (group_id,),
                "donor_ids": (group.donor_id,),
                "ontology_anchor": group.ontology_anchor,
                "proposed_node": group.proposed_node,
                "group_count": 1,
                "cell_count": group.group_size,
                "minimum_affinity": None,
                "mean_affinity": None,
                "mean_quality": group.quality_score,
                "mean_stability": group.stability_score,
                "review_priority": group.review_priority,
                "forced_individual": group_id not in eligible,
            }
        )
    payloads.sort(
        key=lambda value: (-float(value["review_priority"]), str(value["action_id"]))
    )
    return tuple(
        ReviewAction(action_rank=rank, **payload)
        for rank, payload in enumerate(payloads, start=1)
    )


def _maximum_semantic_bucket_size(groups: Sequence[ReviewGroup]) -> int:
    counts: dict[tuple[str, str], int] = {}
    for group in groups:
        key = (group.ontology_anchor, group.proposed_node)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=1)


def _capacity_certified_candidates(
    eligible_groups: Sequence[ReviewGroup],
    *,
    requested_pair_count: int,
    minimum_affinity: float,
    initial_beam_width: int,
) -> tuple[tuple[RegionCandidate, ...], int, int, bool]:
    """Expand the pair beam only when the registered target is not yet feasible."""

    eligible_ids = tuple(group.group_id for group in eligible_groups)
    full_beam = _maximum_semantic_bucket_size(eligible_groups)
    beam = min(initial_beam_width, full_beam)
    while True:
        candidates = build_region_pool(
            eligible_groups,
            packet_sizes=(2,),
            minimum_affinity=minimum_affinity,
            beam_width=beam,
        )
        capacity = maximum_matching_capacity(
            candidates,
            eligible_group_ids=eligible_ids,
        )
        complete = beam >= full_beam
        if capacity >= requested_pair_count or complete:
            return candidates, capacity, beam, complete
        beam = min(full_beam, max(beam + 1, 2 * beam))


def build_capacity_certified_review_plan(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    action_reduction_fraction: float = 0.20,
    minimum_affinity: float = 0.80,
    beam_width: int = 48,
    quality_integer_scale: int = 1_000_000,
    affinity_integer_scale: int = 1_000_000,
    time_limit_seconds_per_phase: float = 180.0,
) -> CapacityCertifiedReviewPlan:
    """Construct scRIVE at the largest certified safe budget up to the request."""

    items = tuple(groups)
    group_by_id = {group.group_id: group for group in items}
    if len(group_by_id) != len(items):
        raise ValueError("group identifiers must be unique")
    eligible = frozenset(str(value) for value in eligible_group_ids)
    if not eligible.issubset(group_by_id):
        raise ValueError("eligible_group_ids contains an unknown group")
    if set(ontology_lift_by_group) != set(eligible):
        raise ValueError("ontology lift must cover every eligible group exactly")
    for group_id, value in ontology_lift_by_group.items():
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError(f"ontology lift must be a non-negative integer: {group_id}")
    if not 0.0 <= action_reduction_fraction <= 0.5:
        raise ValueError("action_reduction_fraction must lie in [0, 0.5]")
    _validate_probability_geometry(items)

    eligible_groups = tuple(group for group in items if group.group_id in eligible)
    requested_target = ceil(action_reduction_fraction * len(items))
    candidates, maximum_capacity, final_beam, complete_graph = (
        _capacity_certified_candidates(
            eligible_groups,
            requested_pair_count=requested_target,
            minimum_affinity=minimum_affinity,
            initial_beam_width=beam_width,
        )
    )
    certified_target = min(requested_target, maximum_capacity)
    if requested_target == 0:
        applicability_status = "FULL_TARGET"
    elif maximum_capacity == 0:
        applicability_status = "NO_SAFE_PAIR"
    elif maximum_capacity < requested_target:
        applicability_status = "CAPACITY_LIMITED"
    else:
        applicability_status = "FULL_TARGET"
    lift_contributions = {
        region.region_id: {
            group_id: int(group_by_id[group_id].group_size)
            * int(ontology_lift_by_group[group_id])
            for group_id in region.group_ids
        }
        for region in candidates
    }
    solution = solve_sparse_exact_k_matching(
        candidates,
        eligible_group_ids=sorted(eligible),
        quality_by_group={
            group_id: float(group_by_id[group_id].quality_score)
            for group_id in sorted(eligible)
        },
        target_pair_count=certified_target,
        lift_contribution_by_region_group=lift_contributions,
        quality_integer_scale=quality_integer_scale,
        affinity_integer_scale=affinity_integer_scale,
        time_limit_seconds_per_phase=time_limit_seconds_per_phase,
    )
    actions = build_actions_from_selected_pairs(
        items, eligible, solution.selected_regions
    )
    emitted = [group_id for action in actions for group_id in action.group_ids]
    complete = sorted(emitted) == sorted(group_by_id)
    unique = len(emitted) == len(set(emitted))
    forced = set(group_by_id).difference(eligible)
    forced_singleton = all(
        action.action_type == "singleton" and action.forced_individual
        for action in actions
        if action.group_ids[0] in forced
    )
    total_actions = len(actions)
    expected_actions = len(items) - certified_target
    if not complete or not unique or not forced_singleton:
        raise RuntimeError("scRIVE plan failed complete-coverage invariants")
    if total_actions != expected_actions:
        raise RuntimeError(
            f"action-count identity failed: {total_actions} != {expected_actions}"
        )
    candidate_hash = _canonical_sha256([asdict(region) for region in candidates])
    pair_hash = _canonical_sha256(
        [asdict(region) for region in solution.selected_regions]
    )
    action_hash = _canonical_sha256([asdict(action) for action in actions])
    return CapacityCertifiedReviewPlan(
        selected_pairs=solution.selected_regions,
        actions=actions,
        phases=solution.phases,
        all_group_count=len(items),
        eligible_group_count=len(eligible),
        forced_group_count=len(forced),
        requested_pair_count=requested_target,
        certified_pair_count=certified_target,
        target_pair_count=certified_target,
        achieved_pair_count=solution.achieved_pair_count,
        maximum_pair_capacity=solution.maximum_pair_capacity,
        capacity_margin=solution.capacity_margin,
        candidate_edge_count=len(candidates),
        initial_beam_width=beam_width,
        final_beam_width=final_beam,
        complete_safe_graph_enumerated=complete_graph,
        applicability_status=applicability_status,
        capacity_limited=maximum_capacity < requested_target,
        target_attainment_fraction=(
            1.0
            if requested_target == 0
            else certified_target / requested_target
        ),
        pair_action_count=len(solution.selected_regions),
        singleton_action_count=sum(
            action.action_type == "singleton" for action in actions
        ),
        total_action_count=total_actions,
        directfine_action_count=len(items),
        action_reduction_fraction=(
            0.0 if not items else (len(items) - total_actions) / len(items)
        ),
        total_cell_weighted_ontology_lift=solution.total_cell_weighted_lift,
        total_integer_group_quality=solution.total_integer_group_quality,
        total_integer_pair_affinity=solution.total_integer_pair_affinity,
        all_phases_proven_optimal=solution.all_phases_proven_optimal,
        complete_coverage=complete,
        no_duplicate_group=unique,
        forced_groups_singleton=forced_singleton,
        candidate_pool_sha256=candidate_hash,
        selected_pairs_sha256=pair_hash,
        action_plan_sha256=action_hash,
    )


def build_exact_k_review_plan(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    action_reduction_fraction: float = 0.20,
    minimum_affinity: float = 0.80,
    beam_width: int = 48,
    quality_integer_scale: int = 1_000_000,
    affinity_integer_scale: int = 1_000_000,
    time_limit_seconds_per_phase: float = 180.0,
) -> CapacityCertifiedReviewPlan:
    """Compatibility entry point for the capacity-certified scRIVE plan."""

    return build_capacity_certified_review_plan(
        groups,
        eligible_group_ids,
        ontology_lift_by_group,
        action_reduction_fraction=action_reduction_fraction,
        minimum_affinity=minimum_affinity,
        beam_width=beam_width,
        quality_integer_scale=quality_integer_scale,
        affinity_integer_scale=affinity_integer_scale,
        time_limit_seconds_per_phase=time_limit_seconds_per_phase,
    )
