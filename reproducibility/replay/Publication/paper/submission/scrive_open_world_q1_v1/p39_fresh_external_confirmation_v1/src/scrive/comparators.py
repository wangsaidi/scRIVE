"""Outcome-blind comparator plans on the frozen scRIVE group and action space."""

from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import asdict, dataclass
from math import ceil
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .matching import solve_sparse_exact_k_matching
from .method import build_actions_from_selected_pairs
from .partition import RegionCandidate, ReviewAction, ReviewGroup, build_region_pool


PAIRING_COMPARATORS = frozenset(
    {
        "RandomPair",
        "GreedyLargest",
        "GreedyAffinity",
        "GreedyPriority",
        "ExactAffinity",
        "ExactMinLift",
    }
)
ORDERING_COMPARATORS = frozenset(
    {"DirectFine", "EntropyQueue", "CoreSetKCenter", "FacilityLocation"}
)


@dataclass(frozen=True)
class ComparatorPlan:
    comparator_id: str
    selected_pairs: tuple[RegionCandidate, ...]
    actions: tuple[ReviewAction, ...]
    target_pair_count: int
    achieved_pair_count: int
    maximum_pair_capacity: int | None
    capacity_margin: int | None
    exact_k_completed: bool
    status: str
    candidate_pool_sha256: str
    selected_pairs_sha256: str
    action_plan_sha256: str
    seed: int | None


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _singleton_id(group_id: str) -> str:
    return f"SG-{hashlib.sha256(group_id.encode('utf-8')).hexdigest()[:20]}"


def _candidate_context(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    *,
    action_reduction_fraction: float,
    minimum_affinity: float,
    beam_width: int,
) -> tuple[
    tuple[ReviewGroup, ...],
    frozenset[str],
    tuple[RegionCandidate, ...],
    int,
    int,
]:
    items = tuple(groups)
    group_by_id = {group.group_id: group for group in items}
    if len(group_by_id) != len(items):
        raise ValueError("group identifiers must be unique")
    eligible = frozenset(str(value) for value in eligible_group_ids)
    if not eligible.issubset(group_by_id):
        raise ValueError("eligible_group_ids contains an unknown group")
    candidates = build_region_pool(
        (group for group in items if group.group_id in eligible),
        packet_sizes=(2,),
        minimum_affinity=minimum_affinity,
        beam_width=beam_width,
    )
    target = ceil(float(action_reduction_fraction) * len(items))
    graph = nx.Graph()
    graph.add_nodes_from(sorted(eligible))
    graph.add_edges_from(
        tuple(sorted(candidate.group_ids)) for candidate in candidates
    )
    capacity = len(nx.max_weight_matching(graph, maxcardinality=True))
    if capacity < target:
        raise RuntimeError(
            f"pair graph fails capacity certificate: capacity={capacity}; target={target}"
        )
    return items, eligible, candidates, target, capacity


def _greedy_pairs(
    comparator_id: str,
    candidates: Sequence[RegionCandidate],
    groups: Mapping[str, ReviewGroup],
    target: int,
) -> tuple[RegionCandidate, ...]:
    if comparator_id == "GreedyLargest":
        key = lambda region: (
            -sum(groups[group_id].group_size for group_id in region.group_ids),
            -region.minimum_affinity,
            region.region_id,
        )
    elif comparator_id == "GreedyAffinity":
        key = lambda region: (
            -region.minimum_affinity,
            -region.mean_review_priority,
            region.region_id,
        )
    elif comparator_id == "GreedyPriority":
        key = lambda region: (
            -region.mean_review_priority,
            -region.minimum_affinity,
            region.region_id,
        )
    else:
        raise ValueError(f"unsupported greedy comparator: {comparator_id}")
    selected: list[RegionCandidate] = []
    occupied: set[str] = set()
    for candidate in sorted(candidates, key=key):
        if occupied.isdisjoint(candidate.group_ids):
            selected.append(candidate)
            occupied.update(candidate.group_ids)
            if len(selected) == target:
                break
    return tuple(sorted(selected, key=lambda region: region.region_id))


def _random_pairs(
    candidates: Sequence[RegionCandidate],
    eligible: Iterable[str],
    target: int,
    seed: int,
) -> tuple[RegionCandidate, ...]:
    rng = np.random.default_rng(seed)
    canonical = tuple(sorted(candidates, key=lambda region: region.region_id))
    weights = rng.random(len(canonical))
    graph = nx.Graph()
    graph.add_nodes_from(sorted(eligible))
    by_pair: dict[tuple[str, str], tuple[RegionCandidate, float]] = {}
    for candidate, weight in zip(canonical, weights, strict=True):
        pair = tuple(sorted(candidate.group_ids))
        by_pair[pair] = (candidate, float(weight))
        graph.add_edge(*pair, weight=float(weight))
    matching = nx.max_weight_matching(graph, maxcardinality=True, weight="weight")
    matched = [by_pair[tuple(sorted(pair))] for pair in matching]
    matched.sort(key=lambda value: (-value[1], value[0].region_id))
    return tuple(
        sorted(
            (candidate for candidate, _ in matched[:target]),
            key=lambda region: region.region_id,
        )
    )


def build_pairing_comparator_plan(
    comparator_id: str,
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    seed: int | None = None,
    action_reduction_fraction: float = 0.20,
    minimum_affinity: float = 0.80,
    beam_width: int = 48,
    time_limit_seconds_per_phase: float = 180.0,
) -> ComparatorPlan:
    if comparator_id not in PAIRING_COMPARATORS:
        raise ValueError(f"unknown pairing comparator: {comparator_id}")
    items, eligible, candidates, target, capacity = _candidate_context(
        groups,
        eligible_group_ids,
        action_reduction_fraction=action_reduction_fraction,
        minimum_affinity=minimum_affinity,
        beam_width=beam_width,
    )
    group_by_id = {group.group_id: group for group in items}
    if set(ontology_lift_by_group) != set(eligible):
        raise ValueError("ontology lift must cover every eligible group exactly")
    if comparator_id == "RandomPair":
        if seed is None:
            raise ValueError("RandomPair requires an explicit seed")
        selected = _random_pairs(candidates, eligible, target, seed)
    elif comparator_id.startswith("Greedy"):
        if seed is not None:
            raise ValueError("deterministic greedy comparators do not accept a seed")
        selected = _greedy_pairs(comparator_id, candidates, group_by_id, target)
    else:
        if seed is not None:
            raise ValueError("exact comparators do not accept a seed")
        if comparator_id == "ExactAffinity":
            lift = {
                candidate.region_id: {
                    group_id: 0 for group_id in candidate.group_ids
                }
                for candidate in candidates
            }
        else:
            lift = {
                candidate.region_id: {
                    group_id: group_by_id[group_id].group_size
                    * int(ontology_lift_by_group[group_id])
                    for group_id in candidate.group_ids
                }
                for candidate in candidates
            }
        solution = solve_sparse_exact_k_matching(
            candidates,
            eligible_group_ids=sorted(eligible),
            quality_by_group={group_id: 0.0 for group_id in sorted(eligible)},
            target_pair_count=target,
            lift_contribution_by_region_group=lift,
            time_limit_seconds_per_phase=time_limit_seconds_per_phase,
        )
        selected = solution.selected_regions
    actions = build_actions_from_selected_pairs(items, eligible, selected)
    completed = len(selected) == target
    status = "PASS_EXACT_K" if completed else "ALGORITHMIC_SHORTFALL"
    return ComparatorPlan(
        comparator_id=comparator_id,
        selected_pairs=tuple(selected),
        actions=actions,
        target_pair_count=target,
        achieved_pair_count=len(selected),
        maximum_pair_capacity=capacity,
        capacity_margin=capacity - target,
        exact_k_completed=completed,
        status=status,
        candidate_pool_sha256=_canonical_sha256(
            [asdict(candidate) for candidate in candidates]
        ),
        selected_pairs_sha256=_canonical_sha256(
            [asdict(candidate) for candidate in selected]
        ),
        action_plan_sha256=_canonical_sha256([asdict(action) for action in actions]),
        seed=seed,
    )


def _singleton_actions(
    groups: Sequence[ReviewGroup],
    eligible: frozenset[str],
    ordered_indices: Sequence[int],
) -> tuple[ReviewAction, ...]:
    actions: list[ReviewAction] = []
    for rank, index in enumerate(ordered_indices, start=1):
        group = groups[index]
        actions.append(
            ReviewAction(
                action_rank=rank,
                action_id=_singleton_id(group.group_id),
                action_type="singleton",
                group_ids=(group.group_id,),
                donor_ids=(group.donor_id,),
                ontology_anchor=group.ontology_anchor,
                proposed_node=group.proposed_node,
                group_count=1,
                cell_count=group.group_size,
                minimum_affinity=None,
                mean_affinity=None,
                mean_quality=group.quality_score,
                mean_stability=group.stability_score,
                review_priority=group.review_priority,
                forced_individual=group.group_id not in eligible,
            )
        )
    return tuple(actions)


def _representations(groups: Sequence[ReviewGroup]) -> np.ndarray:
    matrix = np.asarray([group.representation for group in groups], dtype=float)
    if matrix.ndim != 2 or np.any(~np.isfinite(matrix)) or np.any(matrix < 0.0):
        raise ValueError("group representations must be finite non-negative vectors")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-5):
        raise ValueError("group representations must have unit L2 norm")
    return matrix


def _entropy_order(groups: Sequence[ReviewGroup]) -> tuple[int, ...]:
    matrix = _representations(groups)
    probabilities = np.square(matrix)
    terms = np.zeros_like(probabilities)
    positive = probabilities > 0.0
    terms[positive] = probabilities[positive] * np.log(probabilities[positive])
    entropy = -np.sum(terms, axis=1)
    return tuple(
        sorted(range(len(groups)), key=lambda index: (-entropy[index], groups[index].group_id))
    )


def _coreset_order(groups: Sequence[ReviewGroup]) -> tuple[int, ...]:
    if not groups:
        return ()
    matrix = _representations(groups)
    first = min(
        range(len(groups)),
        key=lambda index: (-groups[index].review_priority, groups[index].group_id),
    )
    order = [first]
    remaining = set(range(len(groups))).difference(order)
    minimum_distance = 1.0 - matrix @ matrix[first]
    while remaining:
        selected = min(
            remaining,
            key=lambda index: (-minimum_distance[index], groups[index].group_id),
        )
        order.append(selected)
        remaining.remove(selected)
        minimum_distance = np.minimum(
            minimum_distance, 1.0 - matrix @ matrix[selected]
        )
    return tuple(order)


def _facility_order(
    groups: Sequence[ReviewGroup], *, neighbor_count: int = 32
) -> tuple[int, ...]:
    if not groups:
        return ()
    matrix = _representations(groups)
    count = len(groups)
    model = NearestNeighbors(
        n_neighbors=min(count, neighbor_count), metric="cosine", algorithm="brute"
    ).fit(matrix)
    distances, indices = model.kneighbors(matrix, return_distance=True)
    inverse: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    for client in range(count):
        for facility, distance in zip(indices[client], distances[client], strict=True):
            inverse[int(facility)].append((client, max(0.0, 1.0 - float(distance))))
    coverage = np.zeros(count, dtype=float)

    def gain(facility: int) -> float:
        return float(
            sum(max(0.0, similarity - coverage[client]) for client, similarity in inverse[facility])
        )

    heap = [(-gain(index), groups[index].group_id, index) for index in range(count)]
    heapq.heapify(heap)
    selected: set[int] = set()
    order: list[int] = []
    while len(order) < count:
        negative, _, facility = heapq.heappop(heap)
        if facility in selected:
            continue
        current_gain = gain(facility)
        while heap and heap[0][2] in selected:
            heapq.heappop(heap)
        upper_bound = -heap[0][0] if heap else float("-inf")
        if current_gain + 1e-12 < upper_bound:
            heapq.heappush(
                heap, (-current_gain, groups[facility].group_id, facility)
            )
            continue
        selected.add(facility)
        order.append(facility)
        for client, similarity in inverse[facility]:
            coverage[client] = max(coverage[client], similarity)
    return tuple(order)


def build_ordering_comparator_plan(
    comparator_id: str,
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
) -> ComparatorPlan:
    if comparator_id not in ORDERING_COMPARATORS:
        raise ValueError(f"unknown ordering comparator: {comparator_id}")
    items = tuple(groups)
    eligible = frozenset(str(value) for value in eligible_group_ids)
    if not eligible.issubset({group.group_id for group in items}):
        raise ValueError("eligible_group_ids contains an unknown group")
    if comparator_id == "DirectFine":
        order = tuple(
            sorted(
                range(len(items)),
                key=lambda index: (-items[index].review_priority, items[index].group_id),
            )
        )
    elif comparator_id == "EntropyQueue":
        order = _entropy_order(items)
    elif comparator_id == "CoreSetKCenter":
        order = _coreset_order(items)
    else:
        order = _facility_order(items)
    actions = _singleton_actions(items, eligible, order)
    empty_hash = _canonical_sha256([])
    return ComparatorPlan(
        comparator_id=comparator_id,
        selected_pairs=(),
        actions=actions,
        target_pair_count=0,
        achieved_pair_count=0,
        maximum_pair_capacity=None,
        capacity_margin=None,
        exact_k_completed=True,
        status="PASS_SINGLETON_ORDERING",
        candidate_pool_sha256=empty_hash,
        selected_pairs_sha256=empty_hash,
        action_plan_sha256=_canonical_sha256([asdict(action) for action in actions]),
        seed=None,
    )
