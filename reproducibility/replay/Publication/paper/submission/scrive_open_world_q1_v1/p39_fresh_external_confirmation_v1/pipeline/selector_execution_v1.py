"""Outcome-blind selector assembly and preregistered scRIVE ablations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from math import ceil, log1p
from statistics import median
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy import sparse

from scrive.evidence import (
    CandidateEvidenceBundle,
    GraphReferenceEvidenceModel,
    build_candidate_evidence,
    fit_reference_evidence,
    posterior_and_nonconformity,
)
from scrive.matching import SparseMilpPhase, solve_sparse_exact_k_matching
from scrive.method import ExactKReviewPlan, build_actions_from_selected_pairs
from scrive.partition import RegionCandidate, ReviewAction, ReviewGroup, build_region_pool
from scrive_open.candidates import CandidateGroup
from scrive_open.ontology import CellOntology

from pipeline.scrive_execution_v1 import (
    RepresentationResult,
    ReviewInputBundle,
    SemanticGroup,
    SemanticGroupPlan,
    build_review_inputs,
    build_semantic_groups,
    canonical_sha256,
    fit_label_blind_representation,
)


@dataclass(frozen=True)
class OutcomeBlindSelectorState:
    representation: RepresentationResult
    reference_model: GraphReferenceEvidenceModel
    query_analysis_indices: np.ndarray
    query_posterior: np.ndarray
    query_unknown_probability: np.ndarray
    query_map_nodes: tuple[str, ...]
    semantic_plan: SemanticGroupPlan
    group_evidence: CandidateEvidenceBundle
    review_inputs: ReviewInputBundle
    probability_boundary_repair: Mapping[str, object]


@dataclass(frozen=True)
class PermissivePairCandidate:
    """Region-compatible pair record that intentionally permits repeat donors."""

    region_id: str
    packet_size: int
    ontology_anchor: str
    proposed_node: str
    group_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    minimum_affinity: float
    mean_affinity: float
    log_median_group_size: float
    mean_quality: float
    mean_stability: float
    mean_review_priority: float


@dataclass(frozen=True)
class FrozenVariantPlan:
    plan_id: str
    status: str
    selected_pairs: tuple[object, ...]
    actions: tuple[ReviewAction, ...]
    phases: tuple[SparseMilpPhase, ...]
    all_group_count: int
    eligible_group_count: int
    target_pair_count: int
    achieved_pair_count: int
    maximum_pair_capacity: int
    capacity_margin: int
    complete_coverage: bool
    no_duplicate_group: bool
    forced_groups_singleton: bool
    all_phases_proven_optimal: bool
    candidate_pool_sha256: str
    selected_pairs_sha256: str
    action_plan_sha256: str


def map_posterior_to_nodes(
    posterior: np.ndarray, class_nodes: Sequence[str]
) -> tuple[str, ...]:
    values = np.asarray(posterior, dtype=float)
    nodes = tuple(map(str, class_nodes))
    if values.ndim != 2 or values.shape[1] != len(nodes) or not nodes:
        raise ValueError("posterior and class nodes are not aligned")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("posterior must be finite and non-negative")
    order = tuple(sorted(range(len(nodes)), key=lambda index: nodes[index]))
    return tuple(
        nodes[
            min(
                order,
                key=lambda index: (-float(values[row, index]), nodes[index]),
            )
        ]
        for row in range(len(values))
    )


def semantic_groups_as_candidates(
    groups: Sequence[SemanticGroup],
) -> tuple[CandidateGroup, ...]:
    return tuple(
        CandidateGroup(
            candidate_id=group.group_id,
            donor_id=group.donor_id,
            cell_indices=group.cell_indices,
            medoid_index=group.medoid_index,
            centroid=group.centroid,
            dispersion=group.dispersion,
            construction=group.construction,
        )
        for group in groups
    )


def build_review_state_from_semantic_groups(
    semantic_plan: SemanticGroupPlan,
    model: GraphReferenceEvidenceModel,
    ontology: CellOntology,
    *,
    credible_mass: float,
    recurrence_knn: int,
    unknown_weights: Mapping[str, float],
    novelty_anchor_backoff_threshold: float,
    novelty_anchor_backoff_levels: int,
    epsilon: float,
    minimum_group_size: int,
    minimum_anchor_mass: float,
    maximum_unknown_probability: float,
) -> tuple[CandidateEvidenceBundle, ReviewInputBundle, dict[str, object]]:
    repair: dict[str, object] = {}
    evidence = build_candidate_evidence(
        semantic_groups_as_candidates(semantic_plan.groups),
        model,
        ontology,
        credible_mass=float(credible_mass),
        recurrence_knn=int(recurrence_knn),
        unknown_weights=unknown_weights,
        novelty_anchor_backoff_threshold=float(novelty_anchor_backoff_threshold),
        novelty_anchor_backoff_levels=int(novelty_anchor_backoff_levels),
        epsilon=float(epsilon),
        boundary_repair_report=repair,
    )
    review = build_review_inputs(
        semantic_plan.groups,
        evidence.evidence,
        class_nodes=model.class_nodes,
        recurrence=evidence.recurrence,
        ontology_parents=ontology.parents,
        minimum_group_size=int(minimum_group_size),
        minimum_anchor_mass=float(minimum_anchor_mass),
        maximum_unknown_probability=float(maximum_unknown_probability),
    )
    return evidence, review, repair


def build_outcome_blind_selector_state(
    counts: sparse.spmatrix,
    feature_ids: Sequence[str],
    roles: Sequence[str],
    donor_ids: Sequence[str],
    reference_node_by_analysis_row: Mapping[int, str],
    ontology: CellOntology,
    *,
    representation_config: Mapping[str, object],
    method_config: Mapping[str, object],
    execution_config: Mapping[str, object],
) -> OutcomeBlindSelectorState:
    role_values = np.asarray(roles, dtype=str)
    donors = np.asarray(donor_ids, dtype=str)
    if counts.shape[0] != len(role_values) or len(role_values) != len(donors):
        raise ValueError("counts, roles, and donors are not aligned")
    expected_roles = {"reference", "calibration", "query"}
    if set(role_values) != expected_roles:
        raise ValueError("selector roles are incomplete or unexpected")
    representation = fit_label_blind_representation(
        counts,
        feature_ids,
        feature_count=int(representation_config["feature_count"]),
        n_components=int(representation_config["latent_components"]),
        random_state=int(representation_config["random_state"]),
    )
    reference_indices = np.flatnonzero(role_values == "reference")
    calibration_indices = np.flatnonzero(role_values == "calibration")
    query_indices = np.flatnonzero(role_values == "query")
    if set(map(int, reference_indices)) != set(map(int, reference_node_by_analysis_row)):
        raise ValueError("reference labels do not exactly cover reference-role rows")
    reference_nodes = tuple(
        str(reference_node_by_analysis_row[int(index)]) for index in reference_indices
    )
    class_to_node = {node: node for node in sorted(set(reference_nodes))}
    model = fit_reference_evidence(
        representation.latent[reference_indices],
        reference_nodes,
        donors[reference_indices],
        representation.latent[calibration_indices],
        class_to_node=class_to_node,
        config={"neighbor_graph": method_config["reference_evidence"]},
    )
    query_posterior, query_unknown, _ = posterior_and_nonconformity(
        representation.latent[query_indices], model
    )
    query_map = map_posterior_to_nodes(query_posterior, model.class_nodes)
    grouping = execution_config["semantic_grouping"]
    semantic = build_semantic_groups(
        representation.latent[query_indices],
        donors[query_indices],
        query_map,
        target_size=int(grouping["target_group_size"]),
        minimum_size=int(grouping["minimum_group_size"]),
        maximum_size=int(grouping["maximum_group_size"]),
        refinement_rounds=int(grouping["centroid_refinement_rounds"]),
        master_seed=int(grouping["master_seed"]),
    )
    evidence_config = execution_config["group_evidence"]
    eligibility = execution_config["region_eligibility"]
    evidence, review, repair = build_review_state_from_semantic_groups(
        semantic,
        model,
        ontology,
        credible_mass=float(evidence_config["credible_anchor_mass"]),
        recurrence_knn=int(evidence_config["cross_donor_recurrence_knn"]),
        unknown_weights=evidence_config["unknown_weights"],
        novelty_anchor_backoff_threshold=float(
            evidence_config["novelty_anchor_backoff_threshold"]
        ),
        novelty_anchor_backoff_levels=int(
            evidence_config["novelty_anchor_backoff_levels"]
        ),
        epsilon=float(evidence_config["epsilon"]),
        minimum_group_size=int(eligibility["minimum_group_size"]),
        minimum_anchor_mass=float(eligibility["minimum_credible_anchor_mass"]),
        maximum_unknown_probability=float(
            eligibility["maximum_unknown_probability"]
        ),
    )
    return OutcomeBlindSelectorState(
        representation=representation,
        reference_model=model,
        query_analysis_indices=query_indices.astype(np.int64),
        query_posterior=np.asarray(query_posterior, dtype=np.float32),
        query_unknown_probability=np.asarray(query_unknown, dtype=np.float32),
        query_map_nodes=query_map,
        semantic_plan=semantic,
        group_evidence=evidence,
        review_inputs=review,
        probability_boundary_repair=repair,
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if a.shape != b.shape or a.ndim != 1 or denominator <= 0:
        raise ValueError("pair representations are invalid")
    return float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))


def _pair_from_groups(
    left: ReviewGroup, right: ReviewGroup
) -> PermissivePairCandidate:
    ordered = tuple(sorted((left, right), key=lambda group: group.group_id))
    if len({group.ontology_anchor for group in ordered}) != 1:
        raise ValueError("pair crosses ontology anchors")
    if len({group.proposed_node for group in ordered}) != 1:
        raise ValueError("pair crosses proposed nodes")
    affinity = _cosine(ordered[0].representation, ordered[1].representation)
    group_ids = tuple(group.group_id for group in ordered)
    anchor = ordered[0].ontology_anchor
    node = ordered[0].proposed_node
    token = "|".join(["2", anchor, node, *group_ids])
    return PermissivePairCandidate(
        region_id=f"RC-{hashlib.sha256(token.encode('utf-8')).hexdigest()[:20]}",
        packet_size=2,
        ontology_anchor=anchor,
        proposed_node=node,
        group_ids=group_ids,
        donor_ids=tuple(group.donor_id for group in ordered),
        minimum_affinity=affinity,
        mean_affinity=affinity,
        log_median_group_size=float(log1p(median(group.group_size for group in ordered))),
        mean_quality=float(np.mean([group.quality_score for group in ordered])),
        mean_stability=float(np.mean([group.stability_score for group in ordered])),
        mean_review_priority=float(
            np.mean([group.review_priority for group in ordered])
        ),
    )


def build_same_donor_permissive_pair_pool(
    groups: Iterable[ReviewGroup],
    *,
    minimum_affinity: float,
    beam_width: int,
) -> tuple[PermissivePairCandidate, ...]:
    items = tuple(groups)
    if len({group.group_id for group in items}) != len(items):
        raise ValueError("group identifiers must be unique")
    buckets: dict[tuple[str, str], list[ReviewGroup]] = {}
    for group in items:
        buckets.setdefault((group.ontology_anchor, group.proposed_node), []).append(group)
    output: dict[str, PermissivePairCandidate] = {}
    for key in sorted(buckets):
        ordered = tuple(
            sorted(
                buckets[key],
                key=lambda group: (
                    -group.review_priority,
                    -group.stability_score,
                    -group.quality_score,
                    group.group_id,
                ),
            )
        )
        for seed in ordered:
            candidates = []
            for candidate in ordered:
                if candidate.group_id <= seed.group_id:
                    continue
                pair = _pair_from_groups(seed, candidate)
                if pair.minimum_affinity + 1e-12 < minimum_affinity:
                    continue
                candidates.append(pair)
            candidates.sort(
                key=lambda pair: (
                    -pair.minimum_affinity,
                    -pair.mean_review_priority,
                    -pair.mean_stability,
                    pair.group_ids,
                )
            )
            for pair in candidates[: int(beam_width)]:
                output[pair.region_id] = pair
    return tuple(sorted(output.values(), key=lambda pair: pair.region_id))


def _coverage_checks(
    groups: Sequence[ReviewGroup],
    eligible: frozenset[str],
    actions: Sequence[ReviewAction],
) -> tuple[bool, bool, bool]:
    all_ids = {group.group_id for group in groups}
    emitted = [group_id for action in actions for group_id in action.group_ids]
    complete = sorted(emitted) == sorted(all_ids)
    unique = len(emitted) == len(set(emitted))
    forced = all_ids.difference(eligible)
    forced_singleton = all(
        action.action_type == "singleton" and action.forced_individual
        for action in actions
        if action.group_ids[0] in forced
    )
    return complete, unique, forced_singleton


def _pair_graph_capacity(
    candidates: Sequence[object], eligible: Iterable[str]
) -> int:
    graph = nx.Graph()
    graph.add_nodes_from(sorted(map(str, eligible)))
    graph.add_edges_from(tuple(sorted(pair.group_ids)) for pair in candidates)
    return len(nx.max_weight_matching(graph, maxcardinality=True))


def build_exact_k_variant(
    plan_id: str,
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    action_reduction_fraction: float,
    minimum_affinity: float,
    beam_width: int,
    time_limit_seconds_per_phase: float,
    zero_lift: bool = False,
    allow_same_donor: bool = False,
    zero_quality: bool = False,
    zero_affinity: bool = False,
) -> FrozenVariantPlan:
    items = tuple(groups)
    eligible = frozenset(map(str, eligible_group_ids))
    group_by_id = {group.group_id: group for group in items}
    if set(ontology_lift_by_group) != set(eligible):
        raise ValueError("ontology lift does not cover eligible groups")
    if allow_same_donor:
        candidates: tuple[object, ...] = build_same_donor_permissive_pair_pool(
            (group for group in items if group.group_id in eligible),
            minimum_affinity=minimum_affinity,
            beam_width=beam_width,
        )
    else:
        candidates = build_region_pool(
            (group for group in items if group.group_id in eligible),
            packet_sizes=(2,),
            minimum_affinity=minimum_affinity,
            beam_width=beam_width,
        )
    target = ceil(float(action_reduction_fraction) * len(items))
    objective_candidates = (
        tuple(
            replace(candidate, minimum_affinity=0.0, mean_affinity=0.0)
            for candidate in candidates
        )
        if zero_affinity
        else candidates
    )
    lift = {
        candidate.region_id: {
            group_id: (
                0
                if zero_lift
                else group_by_id[group_id].group_size
                * int(ontology_lift_by_group[group_id])
            )
            for group_id in candidate.group_ids
        }
        for candidate in objective_candidates
    }
    solution = solve_sparse_exact_k_matching(
        objective_candidates,
        eligible_group_ids=sorted(eligible),
        quality_by_group={
            group_id: (
                0.0 if zero_quality else float(group_by_id[group_id].quality_score)
            )
            for group_id in sorted(eligible)
        },
        target_pair_count=target,
        lift_contribution_by_region_group=lift,
        time_limit_seconds_per_phase=time_limit_seconds_per_phase,
    )
    original_by_id = {candidate.region_id: candidate for candidate in candidates}
    selected = tuple(
        original_by_id[candidate.region_id] for candidate in solution.selected_regions
    )
    actions = build_actions_from_selected_pairs(items, eligible, selected)
    complete, unique, forced = _coverage_checks(items, eligible, actions)
    return FrozenVariantPlan(
        plan_id=plan_id,
        status="PASS_EXACT_K",
        selected_pairs=selected,
        actions=actions,
        phases=solution.phases,
        all_group_count=len(items),
        eligible_group_count=len(eligible),
        target_pair_count=target,
        achieved_pair_count=len(selected),
        maximum_pair_capacity=solution.maximum_pair_capacity,
        capacity_margin=solution.capacity_margin,
        complete_coverage=complete,
        no_duplicate_group=unique,
        forced_groups_singleton=forced,
        all_phases_proven_optimal=solution.all_phases_proven_optimal,
        candidate_pool_sha256=canonical_sha256(
            [asdict(candidate) for candidate in candidates]
        ),
        selected_pairs_sha256=canonical_sha256(
            [asdict(candidate) for candidate in selected]
        ),
        action_plan_sha256=canonical_sha256(
            [asdict(action) for action in actions]
        ),
    )


def build_greedy_no_exact_variant(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    ontology_lift_by_group: Mapping[str, int],
    *,
    action_reduction_fraction: float,
    minimum_affinity: float,
    beam_width: int,
) -> FrozenVariantPlan:
    items = tuple(groups)
    eligible = frozenset(map(str, eligible_group_ids))
    group_by_id = {group.group_id: group for group in items}
    candidates = build_region_pool(
        (group for group in items if group.group_id in eligible),
        packet_sizes=(2,),
        minimum_affinity=minimum_affinity,
        beam_width=beam_width,
    )
    target = ceil(float(action_reduction_fraction) * len(items))

    def key(candidate: RegionCandidate) -> tuple[object, ...]:
        weighted_lift = sum(
            group_by_id[group_id].group_size * int(ontology_lift_by_group[group_id])
            for group_id in candidate.group_ids
        )
        integer_quality = sum(
            round(1_000_000 * group_by_id[group_id].quality_score)
            for group_id in candidate.group_ids
        )
        integer_affinity = round(1_000_000 * candidate.minimum_affinity)
        return (weighted_lift, -integer_quality, -integer_affinity, candidate.region_id)

    selected: list[RegionCandidate] = []
    occupied: set[str] = set()
    for candidate in sorted(candidates, key=key):
        if occupied.isdisjoint(candidate.group_ids):
            selected.append(candidate)
            occupied.update(candidate.group_ids)
            if len(selected) == target:
                break
    selected_tuple = tuple(sorted(selected, key=lambda candidate: candidate.region_id))
    actions = build_actions_from_selected_pairs(items, eligible, selected_tuple)
    complete, unique, forced = _coverage_checks(items, eligible, actions)
    capacity = _pair_graph_capacity(candidates, eligible)
    return FrozenVariantPlan(
        plan_id="scRIVE_no_exact_optimization",
        status=("PASS_EXACT_K" if len(selected_tuple) == target else "ALGORITHMIC_SHORTFALL"),
        selected_pairs=selected_tuple,
        actions=actions,
        phases=(),
        all_group_count=len(items),
        eligible_group_count=len(eligible),
        target_pair_count=target,
        achieved_pair_count=len(selected_tuple),
        maximum_pair_capacity=capacity,
        capacity_margin=capacity - target,
        complete_coverage=complete,
        no_duplicate_group=unique,
        forced_groups_singleton=forced,
        all_phases_proven_optimal=False,
        candidate_pool_sha256=canonical_sha256(
            [asdict(candidate) for candidate in candidates]
        ),
        selected_pairs_sha256=canonical_sha256(
            [asdict(candidate) for candidate in selected_tuple]
        ),
        action_plan_sha256=canonical_sha256(
            [asdict(action) for action in actions]
        ),
    )


def exact_plan_as_variant(plan_id: str, plan: ExactKReviewPlan) -> FrozenVariantPlan:
    return FrozenVariantPlan(
        plan_id=plan_id,
        status="PASS_EXACT_K",
        selected_pairs=tuple(plan.selected_pairs),
        actions=tuple(plan.actions),
        phases=tuple(plan.phases),
        all_group_count=plan.all_group_count,
        eligible_group_count=plan.eligible_group_count,
        target_pair_count=plan.target_pair_count,
        achieved_pair_count=plan.achieved_pair_count,
        maximum_pair_capacity=plan.maximum_pair_capacity,
        capacity_margin=plan.capacity_margin,
        complete_coverage=plan.complete_coverage,
        no_duplicate_group=plan.no_duplicate_group,
        forced_groups_singleton=plan.forced_groups_singleton,
        all_phases_proven_optimal=plan.all_phases_proven_optimal,
        candidate_pool_sha256=plan.candidate_pool_sha256,
        selected_pairs_sha256=plan.selected_pairs_sha256,
        action_plan_sha256=plan.action_plan_sha256,
    )


def compact_plan_metadata(plan: object) -> dict[str, object]:
    fields = (
        "plan_id",
        "comparator_id",
        "status",
        "all_group_count",
        "eligible_group_count",
        "forced_group_count",
        "target_pair_count",
        "achieved_pair_count",
        "maximum_pair_capacity",
        "capacity_margin",
        "pair_action_count",
        "singleton_action_count",
        "total_action_count",
        "directfine_action_count",
        "action_reduction_fraction",
        "all_phases_proven_optimal",
        "complete_coverage",
        "no_duplicate_group",
        "forced_groups_singleton",
        "exact_k_completed",
        "candidate_pool_sha256",
        "selected_pairs_sha256",
        "action_plan_sha256",
        "seed",
    )
    payload = {
        field: getattr(plan, field) for field in fields if hasattr(plan, field)
    }
    payload["plan_record_sha256"] = canonical_sha256(payload)
    return payload


def action_rows(actions: Sequence[ReviewAction]) -> list[dict[str, object]]:
    return [
        {
            **asdict(action),
            "group_ids": json.dumps(action.group_ids, ensure_ascii=True),
            "donor_ids": json.dumps(action.donor_ids, ensure_ascii=True),
        }
        for action in actions
    ]
