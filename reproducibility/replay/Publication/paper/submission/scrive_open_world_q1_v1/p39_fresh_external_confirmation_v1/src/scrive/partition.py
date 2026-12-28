"""Outcome-blind, complete review queues from a constrained candidate hypergraph."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from math import isfinite, log1p, sqrt
from statistics import median
from typing import Iterable, Sequence

import numpy as np
from scipy import optimize, sparse


@dataclass(frozen=True)
class ReviewGroup:
    group_id: str
    donor_id: str
    ontology_anchor: str
    proposed_node: str
    representation: tuple[float, ...]
    group_size: int
    quality_score: float
    stability_score: float
    review_priority: float

    def __post_init__(self) -> None:
        if not all(
            (self.group_id, self.donor_id, self.ontology_anchor, self.proposed_node)
        ):
            raise ValueError("group identifiers and semantic fields must be non-empty")
        if not self.representation:
            raise ValueError("group representation must be non-empty")
        values = np.asarray(self.representation, dtype=float)
        if np.any(~np.isfinite(values)) or float(np.linalg.norm(values)) <= 0.0:
            raise ValueError("group representation must be finite and non-zero")
        if isinstance(self.group_size, bool) or self.group_size <= 0:
            raise ValueError("group_size must be a positive integer")
        for name in ("quality_score", "stability_score", "review_priority"):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class RegionCandidate:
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

    def __post_init__(self) -> None:
        if not self.region_id or not self.ontology_anchor or not self.proposed_node:
            raise ValueError("region identifiers and semantic fields must be non-empty")
        if self.packet_size != len(self.group_ids) or not 2 <= self.packet_size <= 4:
            raise ValueError("region packet size must match two to four groups")
        if len(set(self.group_ids)) != self.packet_size:
            raise ValueError("region groups must be unique")
        if len(self.donor_ids) != self.packet_size or len(set(self.donor_ids)) != self.packet_size:
            raise ValueError("region donors must be unique")
        for name in (
            "minimum_affinity",
            "mean_affinity",
            "log_median_group_size",
            "mean_quality",
            "mean_stability",
            "mean_review_priority",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not -1.0 <= self.minimum_affinity <= self.mean_affinity <= 1.0:
            raise ValueError("region affinities must be ordered within [-1, 1]")

    @property
    def action_savings(self) -> int:
        return self.packet_size - 1


@dataclass(frozen=True)
class LexicographicPhase:
    phase_index: int
    objective_name: str
    objective_value: int
    solver_status: int
    solver_message: str
    solver_success: bool
    mip_gap: float | None
    elapsed_seconds: float
    presolve_enabled: bool = True
    numerical_retry_used: bool = False


@dataclass(frozen=True)
class SetPackingSolution:
    selected_regions: tuple[RegionCandidate, ...]
    phases: tuple[LexicographicPhase, ...]
    primary_action_savings: int
    solver_optimal: bool
    solution_sha256: str


@dataclass(frozen=True)
class ReviewAction:
    action_rank: int
    action_id: str
    action_type: str
    group_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    ontology_anchor: str
    proposed_node: str
    group_count: int
    cell_count: int
    minimum_affinity: float | None
    mean_affinity: float | None
    mean_quality: float
    mean_stability: float
    review_priority: float
    forced_individual: bool


@dataclass(frozen=True)
class FullCoveragePlan:
    selected_regions: tuple[RegionCandidate, ...]
    actions: tuple[ReviewAction, ...]
    phases: tuple[LexicographicPhase, ...]
    all_group_count: int
    eligible_group_count: int
    forced_group_count: int
    region_action_count: int
    singleton_action_count: int
    total_action_count: int
    directfine_action_count: int
    primary_action_savings: int
    action_reduction_fraction: float
    solver_optimal: bool
    selected_regions_sha256: str
    action_plan_sha256: str


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("region representations must have matching vectors")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0.0:
        raise ValueError("region representations must have non-zero norms")
    return max(-1.0, min(1.0, float(np.dot(a, b) / denominator)))


def _group_priority(group: ReviewGroup) -> tuple[float, float, float, str]:
    return (
        -float(group.review_priority),
        -float(group.stability_score),
        -float(group.quality_score),
        group.group_id,
    )


def _region_from_groups(groups: Sequence[ReviewGroup]) -> RegionCandidate:
    ordered = tuple(sorted(groups, key=lambda group: group.group_id))
    group_ids = tuple(group.group_id for group in ordered)
    donor_ids = tuple(group.donor_id for group in ordered)
    if len(donor_ids) != len(set(donor_ids)):
        raise ValueError("candidate region repeats a donor")
    anchors = {group.ontology_anchor for group in ordered}
    nodes = {group.proposed_node for group in ordered}
    if len(anchors) != 1 or len(nodes) != 1:
        raise ValueError("candidate region crosses a semantic family")
    affinities = [
        _cosine(ordered[left].representation, ordered[right].representation)
        for left in range(len(ordered))
        for right in range(left + 1, len(ordered))
    ]
    anchor = next(iter(anchors))
    node = next(iter(nodes))
    token = "|".join([str(len(ordered)), anchor, node, *group_ids])
    return RegionCandidate(
        region_id=f"RC-{hashlib.sha256(token.encode('utf-8')).hexdigest()[:20]}",
        packet_size=len(ordered),
        ontology_anchor=anchor,
        proposed_node=node,
        group_ids=group_ids,
        donor_ids=donor_ids,
        minimum_affinity=float(min(affinities)),
        mean_affinity=float(np.mean(affinities)),
        log_median_group_size=float(log1p(median(group.group_size for group in ordered))),
        mean_quality=float(np.mean([group.quality_score for group in ordered])),
        mean_stability=float(np.mean([group.stability_score for group in ordered])),
        mean_review_priority=float(np.mean([group.review_priority for group in ordered])),
    )


def _beam_regions(
    groups: Sequence[ReviewGroup],
    *,
    packet_size: int,
    minimum_affinity: float,
    beam_width: int,
) -> tuple[RegionCandidate, ...]:
    ordered = tuple(sorted(groups, key=_group_priority))
    similarities = {
        (left.group_id, right.group_id): _cosine(left.representation, right.representation)
        for left in ordered
        for right in ordered
        if left.group_id != right.group_id
    }
    found: dict[str, RegionCandidate] = {}
    for seed in ordered:
        partials: list[tuple[ReviewGroup, ...]] = [(seed,)]
        while partials and len(partials[0]) < packet_size:
            expanded: dict[tuple[str, ...], tuple[ReviewGroup, ...]] = {}
            for partial in partials:
                used_ids = {group.group_id for group in partial}
                used_donors = {group.donor_id for group in partial}
                for candidate in ordered:
                    if (
                        candidate.group_id <= seed.group_id
                        or candidate.group_id in used_ids
                        or candidate.donor_id in used_donors
                    ):
                        continue
                    affinities = [
                        similarities[(candidate.group_id, member.group_id)]
                        for member in partial
                    ]
                    if min(affinities) + 1e-12 < minimum_affinity:
                        continue
                    key = tuple(sorted([*used_ids, candidate.group_id]))
                    expanded[key] = (*partial, candidate)
            ranked = sorted(
                expanded.values(),
                key=lambda partial: (
                    -min(
                        similarities[(partial[left].group_id, partial[right].group_id)]
                        for left in range(len(partial))
                        for right in range(left + 1, len(partial))
                    ),
                    -float(np.mean([group.review_priority for group in partial])),
                    -float(np.mean([group.stability_score for group in partial])),
                    tuple(sorted(group.group_id for group in partial)),
                ),
            )
            partials = ranked[:beam_width]
        for partial in partials:
            if len(partial) == packet_size:
                region = _region_from_groups(partial)
                found[region.region_id] = region
    return tuple(sorted(found.values(), key=lambda region: region.region_id))


def build_region_pool(
    groups: Iterable[ReviewGroup],
    *,
    packet_sizes: Sequence[int] = (2, 3, 4),
    minimum_affinity: float = 0.80,
    beam_width: int = 6,
) -> tuple[RegionCandidate, ...]:
    """Build the frozen finite candidate hypergraph without outcome fields."""

    items = tuple(groups)
    if len({group.group_id for group in items}) != len(items):
        raise ValueError("group identifiers must be unique")
    sizes = tuple(sorted(set(int(size) for size in packet_sizes)))
    if not sizes or any(size not in {2, 3, 4} for size in sizes):
        raise ValueError("packet_sizes must be a non-empty subset of 2, 3, and 4")
    if not 0.0 <= minimum_affinity <= 1.0:
        raise ValueError("minimum_affinity must lie in [0, 1]")
    if isinstance(beam_width, bool) or beam_width <= 0:
        raise ValueError("beam_width must be positive")
    buckets: dict[tuple[str, str], list[ReviewGroup]] = {}
    for group in items:
        buckets.setdefault((group.ontology_anchor, group.proposed_node), []).append(group)
    regions: dict[str, RegionCandidate] = {}
    for key in sorted(buckets):
        donor_count = len({group.donor_id for group in buckets[key]})
        for size in sizes:
            if donor_count < size:
                continue
            for region in _beam_regions(
                buckets[key],
                packet_size=size,
                minimum_affinity=minimum_affinity,
                beam_width=beam_width,
            ):
                regions[region.region_id] = region
    return tuple(sorted(regions.values(), key=lambda region: region.region_id))


def _stable_hash_score(region_id: str, scale: int) -> int:
    raw = int(hashlib.sha256(region_id.encode("utf-8")).hexdigest()[:16], 16)
    return 1 + raw % scale


def _objective_vectors(
    regions: Sequence[RegionCandidate],
    *,
    integer_score_scale: int,
) -> tuple[tuple[str, np.ndarray], ...]:
    savings = np.asarray([region.action_savings for region in regions], dtype=np.int64)

    def weighted(attribute: str) -> np.ndarray:
        values = np.asarray(
            [round(integer_score_scale * float(getattr(region, attribute))) for region in regions],
            dtype=np.int64,
        )
        return savings * values

    hashes = np.asarray(
        [_stable_hash_score(region.region_id, integer_score_scale) for region in regions],
        dtype=np.int64,
    )
    return (
        ("total_action_savings", savings),
        ("savings_weighted_minimum_affinity", weighted("minimum_affinity")),
        ("savings_weighted_mean_stability", weighted("mean_stability")),
        ("savings_weighted_mean_quality", weighted("mean_quality")),
        ("savings_weighted_mean_review_priority", weighted("mean_review_priority")),
        ("savings_weighted_stable_hash_score", savings * hashes),
    )


def solve_lexicographic_set_packing(
    region_candidates: Sequence[RegionCandidate],
    *,
    integer_score_scale: int = 1_000_000,
    time_limit_seconds_per_phase: float = 180.0,
    mip_relative_gap: float = 0.0,
    require_proven_optimality: bool = True,
    objective_names: Sequence[str] | None = None,
) -> SetPackingSolution:
    """Solve action savings first, then lock each outcome-blind tie objective."""

    regions = tuple(region_candidates)
    if len({region.region_id for region in regions}) != len(regions):
        raise ValueError("region identifiers must be unique")
    if isinstance(integer_score_scale, bool) or integer_score_scale <= 0:
        raise ValueError("integer_score_scale must be positive")
    if time_limit_seconds_per_phase <= 0:
        raise ValueError("time_limit_seconds_per_phase must be positive")
    if not 0.0 <= mip_relative_gap < 1.0:
        raise ValueError("mip_relative_gap must lie in [0, 1)")
    all_objectives = _objective_vectors(regions, integer_score_scale=integer_score_scale)
    if objective_names is None:
        objectives = all_objectives
    else:
        requested = tuple(objective_names)
        available = {name for name, _ in all_objectives}
        if not requested or requested[0] != "total_action_savings":
            raise ValueError("objective_names must begin with total_action_savings")
        if len(requested) != len(set(requested)) or not set(requested).issubset(available):
            raise ValueError("objective_names contains duplicates or unknown objectives")
        by_name = dict(all_objectives)
        objectives = tuple((name, by_name[name]) for name in requested)
    if not regions:
        phases = tuple(
            LexicographicPhase(
                phase_index=index,
                objective_name=name,
                objective_value=0,
                solver_status=0,
                solver_message="empty candidate hypergraph; all-singleton optimum",
                solver_success=True,
                mip_gap=0.0,
                elapsed_seconds=0.0,
            )
            for index, (name, _) in enumerate(objectives, start=1)
        )
        digest = _canonical_sha256({"selected_region_ids": [], "phases": [asdict(p) for p in phases]})
        return SetPackingSolution((), phases, 0, True, digest)

    group_ids = tuple(sorted({group for region in regions for group in region.group_ids}))
    group_index = {group_id: index for index, group_id in enumerate(group_ids)}
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for column, region in enumerate(regions):
        for group_id in region.group_ids:
            rows.append(group_index[group_id])
            columns.append(column)
            values.append(1.0)
    incidence = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(len(group_ids), len(regions)),
        dtype=float,
    ).tocsr()
    locked_vectors: list[np.ndarray] = []
    locked_values: list[int] = []
    phases: list[LexicographicPhase] = []
    selected_mask: np.ndarray | None = None
    for phase_index, (name, coefficient_int) in enumerate(objectives, start=1):
        matrices = [incidence]
        lower = [np.full(len(group_ids), -np.inf, dtype=float)]
        upper = [np.ones(len(group_ids), dtype=float)]
        if locked_vectors:
            lock_matrix = sparse.csr_matrix(np.vstack(locked_vectors).astype(float))
            matrices.append(lock_matrix)
            fixed = np.asarray(locked_values, dtype=float)
            lower.append(fixed)
            upper.append(fixed)
        constraint = optimize.LinearConstraint(
            sparse.vstack(matrices, format="csr"),
            np.concatenate(lower),
            np.concatenate(upper),
        )
        started = time.perf_counter()
        def execute(*, presolve: bool) -> object:
            return optimize.milp(
                c=-coefficient_int.astype(float),
                integrality=np.ones(len(regions), dtype=np.uint8),
                bounds=optimize.Bounds(np.zeros(len(regions)), np.ones(len(regions))),
                constraints=constraint,
                options={
                    "time_limit": float(time_limit_seconds_per_phase),
                    "mip_rel_gap": float(mip_relative_gap),
                    "presolve": presolve,
                    "disp": False,
                },
            )

        result = execute(presolve=True)
        retry_used = False
        presolve_enabled = True
        # A prior-phase integer solution is an explicit feasibility witness for
        # every later lock. HiGHS can falsely declare these highly constrained
        # models infeasible during presolve; retry the identical model without
        # presolve, then verify every integer lock exactly below.
        if int(result.status) == 2 and locked_vectors and selected_mask is not None:
            result = execute(presolve=False)
            retry_used = True
            presolve_enabled = False
        elapsed = time.perf_counter() - started
        success = bool(result.success and result.status == 0 and result.x is not None)
        gap_value = getattr(result, "mip_gap", None)
        gap = None if gap_value is None else float(gap_value)
        if not success:
            phase = LexicographicPhase(
                phase_index=phase_index,
                objective_name=name,
                objective_value=-1,
                solver_status=int(result.status),
                solver_message=str(result.message),
                solver_success=False,
                mip_gap=gap,
                elapsed_seconds=float(elapsed),
                presolve_enabled=presolve_enabled,
                numerical_retry_used=retry_used,
            )
            phases.append(phase)
            if require_proven_optimality:
                raise RuntimeError(
                    f"lexicographic phase {phase_index} ({name}) was not proven optimal: "
                    f"status={result.status}; {result.message}"
                )
            break
        selected_mask = np.asarray(result.x >= 0.5, dtype=bool)
        value = int(np.dot(coefficient_int, selected_mask.astype(np.int64)))
        for previous_vector, previous_value in zip(
            locked_vectors, locked_values, strict=True
        ):
            observed = int(np.dot(previous_vector, selected_mask.astype(np.int64)))
            if observed != previous_value:
                raise RuntimeError("solver violated an earlier lexicographic objective lock")
        phases.append(
            LexicographicPhase(
                phase_index=phase_index,
                objective_name=name,
                objective_value=value,
                solver_status=int(result.status),
                solver_message=str(result.message),
                solver_success=True,
                mip_gap=gap,
                elapsed_seconds=float(elapsed),
                presolve_enabled=presolve_enabled,
                numerical_retry_used=retry_used,
            )
        )
        locked_vectors.append(coefficient_int)
        locked_values.append(value)

    if selected_mask is None:
        selected_mask = np.zeros(len(regions), dtype=bool)
    selected = tuple(
        region for region, keep in zip(regions, selected_mask, strict=True) if keep
    )
    seen: set[str] = set()
    for region in selected:
        if seen.intersection(region.group_ids):
            raise RuntimeError("solver returned overlapping selected regions")
        seen.update(region.group_ids)
    optimal = len(phases) == len(objectives) and all(phase.solver_success for phase in phases)
    payload = {
        "selected_region_ids": sorted(region.region_id for region in selected),
        "phase_objectives": [
            {"name": phase.objective_name, "value": phase.objective_value}
            for phase in phases
        ],
    }
    return SetPackingSolution(
        selected_regions=tuple(sorted(selected, key=lambda region: region.region_id)),
        phases=tuple(phases),
        primary_action_savings=(phases[0].objective_value if phases else 0),
        solver_optimal=optimal,
        solution_sha256=_canonical_sha256(payload),
    )


def greedy_pack(
    region_candidates: Sequence[RegionCandidate],
    *,
    strategy: str,
    seed: int | None = None,
) -> tuple[RegionCandidate, ...]:
    """Return a deterministic heuristic set packing, or a seeded random packing."""

    regions = tuple(region_candidates)
    if strategy == "largest_first":
        ordered = sorted(
            regions,
            key=lambda region: (
                -region.action_savings,
                -region.minimum_affinity,
                -region.mean_stability,
                -region.mean_quality,
                region.region_id,
            ),
        )
    elif strategy == "affinity_first":
        ordered = sorted(
            regions,
            key=lambda region: (
                -region.minimum_affinity,
                -region.action_savings,
                -region.mean_stability,
                -region.mean_quality,
                region.region_id,
            ),
        )
    elif strategy == "priority_first":
        ordered = sorted(
            regions,
            key=lambda region: (
                -region.mean_review_priority,
                -region.action_savings,
                -region.minimum_affinity,
                region.region_id,
            ),
        )
    elif strategy == "random":
        if seed is None:
            raise ValueError("random greedy packing requires an explicit seed")
        canonical = tuple(sorted(regions, key=lambda region: region.region_id))
        permutation = np.random.default_rng(seed).permutation(len(canonical))
        ordered = [canonical[int(index)] for index in permutation]
    else:
        raise ValueError(f"unknown greedy strategy: {strategy}")
    selected: list[RegionCandidate] = []
    occupied: set[str] = set()
    for region in ordered:
        if occupied.isdisjoint(region.group_ids):
            selected.append(region)
            occupied.update(region.group_ids)
    return tuple(sorted(selected, key=lambda region: region.region_id))


def _singleton_action_id(group_id: str) -> str:
    return f"SG-{hashlib.sha256(group_id.encode('utf-8')).hexdigest()[:20]}"


def build_full_coverage_plan(
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    region_candidates: Sequence[RegionCandidate],
    *,
    integer_score_scale: int = 1_000_000,
    minimum_affinity: float = 0.80,
    time_limit_seconds_per_phase: float = 180.0,
    mip_relative_gap: float = 0.0,
    require_proven_optimality: bool = True,
) -> FullCoveragePlan:
    """Select non-overlapping regions and append every uncovered group as a singleton."""

    items = tuple(groups)
    group_by_id = {group.group_id: group for group in items}
    if len(group_by_id) != len(items):
        raise ValueError("group identifiers must be unique")
    eligible = frozenset(str(value) for value in eligible_group_ids)
    if not eligible.issubset(group_by_id):
        raise ValueError("eligible_group_ids contains an unknown group")
    forced = frozenset(group_by_id).difference(eligible)
    regions = tuple(region_candidates)
    for region in regions:
        if not set(region.group_ids).issubset(eligible):
            raise ValueError("candidate hyperedge contains a forced-individual group")
    solution = solve_lexicographic_set_packing(
        regions,
        integer_score_scale=integer_score_scale,
        time_limit_seconds_per_phase=time_limit_seconds_per_phase,
        mip_relative_gap=mip_relative_gap,
        require_proven_optimality=require_proven_optimality,
    )
    covered = {
        group_id
        for region in solution.selected_regions
        for group_id in region.group_ids
    }
    action_payloads: list[dict[str, object]] = []
    for region in solution.selected_regions:
        members = [group_by_id[group_id] for group_id in region.group_ids]
        action_payloads.append(
            {
                "action_id": region.region_id,
                "action_type": "region",
                "group_ids": region.group_ids,
                "donor_ids": region.donor_ids,
                "ontology_anchor": region.ontology_anchor,
                "proposed_node": region.proposed_node,
                "group_count": region.packet_size,
                "cell_count": int(sum(group.group_size for group in members)),
                "minimum_affinity": region.minimum_affinity,
                "mean_affinity": region.mean_affinity,
                "mean_quality": region.mean_quality,
                "mean_stability": region.mean_stability,
                "review_priority": region.mean_review_priority,
                "forced_individual": False,
            }
        )
    for group_id in sorted(set(group_by_id).difference(covered)):
        group = group_by_id[group_id]
        action_payloads.append(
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
                "forced_individual": group_id in forced,
            }
        )
    action_payloads.sort(
        key=lambda item: (-float(item["review_priority"]), str(item["action_id"]))
    )
    actions = tuple(
        ReviewAction(action_rank=index, **payload)
        for index, payload in enumerate(action_payloads, start=1)
    )
    selected_digest = _canonical_sha256(
        [region.region_id for region in solution.selected_regions]
    )
    action_digest = _canonical_sha256(
        [
            {
                "action_rank": action.action_rank,
                "action_id": action.action_id,
                "action_type": action.action_type,
                "group_ids": action.group_ids,
            }
            for action in actions
        ]
    )
    directfine = len(items)
    total = len(actions)
    plan = FullCoveragePlan(
        selected_regions=solution.selected_regions,
        actions=actions,
        phases=solution.phases,
        all_group_count=directfine,
        eligible_group_count=len(eligible),
        forced_group_count=len(forced),
        region_action_count=len(solution.selected_regions),
        singleton_action_count=sum(action.action_type == "singleton" for action in actions),
        total_action_count=total,
        directfine_action_count=directfine,
        primary_action_savings=solution.primary_action_savings,
        action_reduction_fraction=(0.0 if directfine == 0 else (directfine - total) / directfine),
        solver_optimal=solution.solver_optimal,
        selected_regions_sha256=selected_digest,
        action_plan_sha256=action_digest,
    )
    validate_full_coverage_plan(
        plan,
        groups=items,
        eligible_group_ids=eligible,
        minimum_affinity=minimum_affinity,
    )
    return plan


def validate_full_coverage_plan(
    plan: FullCoveragePlan,
    *,
    groups: Sequence[ReviewGroup],
    eligible_group_ids: Iterable[str],
    minimum_affinity: float,
) -> dict[str, bool]:
    """Raise on a broken proof obligation and return machine-readable checks."""

    group_by_id = {group.group_id: group for group in groups}
    eligible = frozenset(str(value) for value in eligible_group_ids)
    forced = frozenset(group_by_id).difference(eligible)
    emitted = [group_id for action in plan.actions for group_id in action.group_ids]
    checks = {
        "complete_coverage": sorted(emitted) == sorted(group_by_id),
        "no_duplicate_group": len(emitted) == len(set(emitted)),
        "forced_groups_singleton": all(
            action.action_type == "singleton" and action.forced_individual
            for action in plan.actions
            if action.group_ids[0] in forced
        ),
        "all_region_constraints": True,
        "action_count_identity": plan.total_action_count
        == plan.directfine_action_count - plan.primary_action_savings,
        "not_above_directfine": plan.total_action_count <= plan.directfine_action_count,
        "solver_optimal": plan.solver_optimal,
    }
    for region in plan.selected_regions:
        members = [group_by_id[group_id] for group_id in region.group_ids]
        valid = (
            set(region.group_ids).issubset(eligible)
            and len({group.donor_id for group in members}) == region.packet_size
            and len({group.ontology_anchor for group in members}) == 1
            and len({group.proposed_node for group in members}) == 1
            and region.minimum_affinity + 1e-12 >= minimum_affinity
        )
        checks["all_region_constraints"] = checks["all_region_constraints"] and valid
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"full-coverage plan failed: {', '.join(failed)}")
    return checks
