"""Deterministic execution primitives for the frozen scRIVE pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import ceil, exp, sqrt
from statistics import median
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

from scrive.partition import ReviewGroup


@dataclass(frozen=True)
class RepresentationResult:
    latent: np.ndarray
    selected_indices: np.ndarray
    selected_variance: np.ndarray
    library_sizes: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray


@dataclass(frozen=True)
class SemanticGroup:
    group_id: str
    donor_id: str
    semantic_node: str
    cell_indices: tuple[int, ...]
    medoid_index: int
    centroid: tuple[float, ...]
    dispersion: float
    construction: str

    @property
    def size(self) -> int:
        return len(self.cell_indices)


@dataclass(frozen=True)
class SemanticGroupPlan:
    groups: tuple[SemanticGroup, ...]
    target_size: int
    minimum_size: int
    maximum_size: int
    refinement_rounds: int
    subminimum_strata: tuple[tuple[str, int], ...]
    subminimum_cells: int
    plan_sha256: str


@dataclass(frozen=True)
class ReviewInputBundle:
    groups: tuple[ReviewGroup, ...]
    eligible_group_ids: frozenset[str]
    ontology_lift_by_group: Mapping[str, int]
    forced_reasons_by_group: Mapping[str, tuple[str, ...]]
    original_map_node_by_group: Mapping[str, str]


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_hex(seed: str, *parts: object) -> str:
    payload = "\x1f".join([str(seed), *map(str, parts)]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_seed(master_seed: int, *parts: str) -> int:
    payload = "\x1f".join([str(master_seed), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def balanced_capacity_apportionment(
    capacities: Mapping[str, int],
    target: int,
    *,
    seed: str,
    scope: str,
) -> dict[str, int]:
    """Allocate an exact target as evenly as capacity permits."""

    available = {str(key): int(value) for key, value in capacities.items()}
    if not available or any(value < 0 for value in available.values()):
        raise ValueError("capacities must be a non-empty non-negative mapping")
    if isinstance(target, bool) or target < 0 or target > sum(available.values()):
        raise ValueError("target is infeasible under the supplied capacities")
    allocation = {key: 0 for key in available}
    remaining = int(target)
    stable = sorted(
        available,
        key=lambda key: (_stable_hex(seed, scope, key), key),
    )
    while remaining:
        active = [key for key in stable if allocation[key] < available[key]]
        if not active:
            raise RuntimeError("capacity apportionment exhausted before target")
        equal_increment = remaining // len(active)
        if equal_increment:
            progress = 0
            for key in active:
                increment = min(equal_increment, available[key] - allocation[key])
                allocation[key] += increment
                remaining -= increment
                progress += increment
            if progress:
                continue
        for key in active:
            if not remaining:
                break
            allocation[key] += 1
            remaining -= 1
    if sum(allocation.values()) != target:
        raise RuntimeError("capacity apportionment did not meet its exact target")
    return allocation


def select_cells_by_hash(
    cell_ids: Sequence[str],
    donor_ids: Sequence[str],
    allocation: Mapping[str, int],
    *,
    seed: str,
    dataset_id: str,
    outer_fold: int,
    role: str,
) -> np.ndarray:
    """Select each donor quota without labels and return a stable row order."""

    cells = np.asarray(cell_ids, dtype=str)
    donors = np.asarray(donor_ids, dtype=str)
    if len(cells) != len(donors) or len(set(cells)) != len(cells):
        raise ValueError("cell and donor vectors must align with unique cell IDs")
    selected: list[int] = []
    donor_order = sorted(
        allocation,
        key=lambda donor: (
            _stable_hex(seed, dataset_id, outer_fold, role, "donor", donor),
            donor,
        ),
    )
    for donor in donor_order:
        indices = np.flatnonzero(donors == donor)
        count = int(allocation[donor])
        if count > len(indices):
            raise ValueError(f"allocation exceeds donor capacity: {donor}")
        ordered = sorted(
            (int(index) for index in indices),
            key=lambda index: (
                _stable_hex(
                    seed,
                    dataset_id,
                    outer_fold,
                    role,
                    donor,
                    cells[index],
                ),
                cells[index],
            ),
        )
        selected.extend(ordered[:count])
    if len(selected) != sum(int(value) for value in allocation.values()):
        raise RuntimeError("cell selection did not meet the allocated target")
    return np.asarray(selected, dtype=np.int64)


def normalize_log1p(
    counts: sparse.spmatrix, *, target_sum: float = 10_000.0
) -> tuple[sparse.csr_matrix, np.ndarray]:
    values = sparse.csr_matrix(counts, dtype=np.float32, copy=True)
    if np.any(~np.isfinite(values.data)) or np.any(values.data < 0):
        raise ValueError("counts must be finite and non-negative")
    library_sizes = np.asarray(values.sum(axis=1)).ravel().astype(np.float64)
    if np.any(~np.isfinite(library_sizes)) or np.any(library_sizes <= 0):
        raise ValueError("every included cell must have a positive finite library size")
    scales = (float(target_sum) / library_sizes).astype(np.float32)
    values.data *= np.repeat(scales, np.diff(values.indptr))
    np.log1p(values.data, out=values.data)
    values.eliminate_zeros()
    values.sort_indices()
    return values, library_sizes


def population_variance(
    values: sparse.csr_matrix, *, chunk_nnz: int = 20_000_000
) -> np.ndarray:
    matrix = sparse.csr_matrix(values, dtype=np.float32, copy=False)
    sums = np.zeros(matrix.shape[1], dtype=np.float64)
    sums_squared = np.zeros(matrix.shape[1], dtype=np.float64)
    for start in range(0, matrix.nnz, int(chunk_nnz)):
        stop = min(matrix.nnz, start + int(chunk_nnz))
        columns = matrix.indices[start:stop]
        data = matrix.data[start:stop].astype(np.float64, copy=False)
        sums += np.bincount(columns, weights=data, minlength=matrix.shape[1])
        sums_squared += np.bincount(
            columns, weights=np.square(data), minlength=matrix.shape[1]
        )
    mean = sums / matrix.shape[0]
    return np.maximum(sums_squared / matrix.shape[0] - mean * mean, 0.0)


def fit_label_blind_representation(
    counts: sparse.spmatrix,
    feature_ids: Sequence[str],
    *,
    feature_count: int = 2000,
    n_components: int = 50,
    random_state: int = 20260821,
) -> RepresentationResult:
    normalized, library_sizes = normalize_log1p(counts)
    identifiers = np.asarray(feature_ids, dtype=str)
    if len(identifiers) != normalized.shape[1] or len(set(identifiers)) != len(identifiers):
        raise ValueError("feature identifiers must be unique and matrix aligned")
    variance = population_variance(normalized)
    order = np.lexsort((identifiers, -variance))
    selected = order[: min(int(feature_count), len(order))].astype(np.int64)
    work = normalized[:, selected].tocsr()
    components = min(int(n_components), work.shape[0] - 1, work.shape[1] - 1)
    if components < 2:
        raise ValueError("at least two latent components are required")
    model = TruncatedSVD(
        n_components=components,
        algorithm="randomized",
        n_iter=5,
        n_oversamples=10,
        random_state=int(random_state),
        tol=0.0,
    )
    latent = np.asarray(model.fit_transform(work), dtype=np.float32)
    if np.any(~np.isfinite(latent)):
        raise RuntimeError("latent representation contains non-finite values")
    return RepresentationResult(
        latent=latent,
        selected_indices=selected,
        selected_variance=variance[selected],
        library_sizes=library_sizes,
        components=np.asarray(model.components_, dtype=np.float32),
        explained_variance_ratio=np.asarray(
            model.explained_variance_ratio_, dtype=np.float64
        ),
    )


def _balanced_assignment(
    points: np.ndarray,
    global_indices: np.ndarray,
    *,
    n_groups: int,
    seed: int,
    refinement_rounds: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_groups == 1:
        return (
            np.zeros(len(points), dtype=np.int64),
            np.asarray(points.mean(axis=0, keepdims=True), dtype=np.float32),
        )
    model = MiniBatchKMeans(
        n_clusters=n_groups,
        random_state=seed,
        n_init=3,
        batch_size=min(4096, max(256, len(points))),
        max_iter=100,
        reassignment_ratio=0.0,
    )
    raw_labels = model.fit_predict(points)
    centers = np.asarray(model.cluster_centers_, dtype=np.float32)
    raw_counts = np.bincount(raw_labels, minlength=n_groups)
    base = len(points) // n_groups
    remainder = len(points) % n_groups
    capacities = np.full(n_groups, base, dtype=np.int64)
    extra_order = np.lexsort((np.arange(n_groups), -raw_counts))
    capacities[extra_order[:remainder]] += 1
    assignment = np.full(len(points), -1, dtype=np.int64)
    for _ in range(refinement_rounds + 1):
        squared = (
            np.sum(points * points, axis=1, keepdims=True)
            + np.sum(centers * centers, axis=1)[None, :]
            - 2.0 * points @ centers.T
        )
        squared = np.maximum(squared, 0.0)
        preferences = np.argsort(squared, axis=1, kind="stable")
        nearest = squared[np.arange(len(points)), preferences[:, 0]]
        second = squared[np.arange(len(points)), preferences[:, 1]]
        margin = second - nearest
        cell_order = np.lexsort((global_indices, -margin))
        remaining = capacities.copy()
        assignment.fill(-1)
        for cell in cell_order:
            for center in preferences[cell]:
                if remaining[center] > 0:
                    assignment[cell] = int(center)
                    remaining[center] -= 1
                    break
        if np.any(assignment < 0) or np.any(remaining != 0):
            raise RuntimeError("capacity-constrained assignment did not terminate exactly")
        centers = np.vstack(
            [points[assignment == center].mean(axis=0) for center in range(n_groups)]
        ).astype(np.float32)
    return assignment, centers


def build_semantic_groups(
    embedding: np.ndarray,
    donor_ids: Iterable[str],
    semantic_nodes: Iterable[str],
    *,
    target_size: int = 32,
    minimum_size: int = 5,
    maximum_size: int = 80,
    refinement_rounds: int = 2,
    master_seed: int = 20261104,
) -> SemanticGroupPlan:
    coordinates = np.asarray(embedding, dtype=np.float32)
    donors = np.asarray(list(donor_ids), dtype=str)
    strata = np.asarray(list(semantic_nodes), dtype=str)
    if (
        coordinates.ndim != 2
        or not len(coordinates)
        or len(coordinates) != len(donors)
        or len(coordinates) != len(strata)
    ):
        raise ValueError("embedding, donor IDs, and semantic nodes must align")
    if np.any(~np.isfinite(coordinates)) or any(not value for value in donors):
        raise ValueError("grouping inputs must be finite and non-empty")
    if any(not value for value in strata) or not minimum_size <= target_size <= maximum_size:
        raise ValueError("semantic strata or group-size bounds are invalid")
    if refinement_rounds < 0:
        raise ValueError("refinement_rounds must be non-negative")

    groups: list[SemanticGroup] = []
    subminimum: list[tuple[str, int]] = []
    for donor in sorted(np.unique(donors)):
        for stratum in sorted(np.unique(strata[donors == donor])):
            members = np.flatnonzero((donors == donor) & (strata == stratum))
            key = f"{donor}|{stratum}"
            token = hashlib.sha256(stratum.encode("utf-8")).hexdigest()[:10]
            if len(members) < minimum_size:
                values = coordinates[members]
                centroid = values.mean(axis=0)
                distances = np.linalg.norm(values - centroid, axis=1)
                medoid_index = int(members[int(np.argmin(distances))])
                groups.append(
                    SemanticGroup(
                        group_id=f"{donor}::S{token}::Q00000",
                        donor_id=donor,
                        semantic_node=stratum,
                        cell_indices=tuple(int(value) for value in np.sort(members)),
                        medoid_index=medoid_index,
                        centroid=tuple(float(value) for value in centroid),
                        dispersion=float(np.sqrt(np.mean(distances**2))),
                        construction="semantic_subminimum_individual_queue",
                    )
                )
                subminimum.append((key, len(members)))
                continue
            lower = int(ceil(len(members) / maximum_size))
            upper = len(members) // minimum_size
            n_groups = min(upper, max(lower, int(round(len(members) / target_size))))
            assignment, _ = _balanced_assignment(
                coordinates[members],
                members,
                n_groups=n_groups,
                seed=_stable_seed(master_seed, donor, stratum, "semantic-balanced"),
                refinement_rounds=refinement_rounds,
            )
            pending: list[tuple[int, np.ndarray, np.ndarray, float]] = []
            for cluster in range(n_groups):
                global_members = members[np.flatnonzero(assignment == cluster)]
                values = coordinates[global_members]
                centroid = values.mean(axis=0)
                distances = np.linalg.norm(values - centroid, axis=1)
                medoid_index = int(global_members[int(np.argmin(distances))])
                pending.append(
                    (
                        medoid_index,
                        np.sort(global_members),
                        centroid,
                        float(np.sqrt(np.mean(distances**2))),
                    )
                )
            pending.sort(key=lambda value: value[0])
            for ordinal, (medoid_index, indices, centroid, dispersion) in enumerate(pending):
                groups.append(
                    SemanticGroup(
                        group_id=f"{donor}::S{token}::C{ordinal:05d}",
                        donor_id=donor,
                        semantic_node=stratum,
                        cell_indices=tuple(int(value) for value in indices),
                        medoid_index=medoid_index,
                        centroid=tuple(float(value) for value in centroid),
                        dispersion=dispersion,
                        construction="semantic_capacity_balanced_metacell",
                    )
                )
    groups.sort(key=lambda group: (group.donor_id, group.group_id))
    covered = sorted(index for group in groups for index in group.cell_indices)
    if covered != list(range(len(coordinates))):
        raise RuntimeError("semantic groups do not form an exact cell partition")
    for group in groups:
        if len({donors[index] for index in group.cell_indices}) != 1:
            raise RuntimeError("semantic group crosses donors")
        if len({strata[index] for index in group.cell_indices}) != 1:
            raise RuntimeError("semantic group crosses MAP ontology nodes")
        if group.construction.endswith("metacell") and not (
            minimum_size <= group.size <= maximum_size
        ):
            raise RuntimeError("balanced semantic group violates size bounds")
    payload = {
        "groups": [asdict(group) for group in groups],
        "target_size": target_size,
        "minimum_size": minimum_size,
        "maximum_size": maximum_size,
        "refinement_rounds": refinement_rounds,
        "master_seed": master_seed,
        "subminimum_strata": sorted(subminimum),
    }
    return SemanticGroupPlan(
        groups=tuple(groups),
        target_size=target_size,
        minimum_size=minimum_size,
        maximum_size=maximum_size,
        refinement_rounds=refinement_rounds,
        subminimum_strata=tuple(sorted(subminimum)),
        subminimum_cells=sum(size for _, size in subminimum),
        plan_sha256=canonical_sha256(payload),
    )


def shortest_parent_distance(
    child: str, ancestor: str, parents: Mapping[str, Iterable[str]]
) -> int | None:
    if child == ancestor:
        return 0
    visited = {child}
    frontier = [(parent, 1) for parent in parents.get(child, ())]
    while frontier:
        node, distance = frontier.pop(0)
        if node == ancestor:
            return distance
        if node in visited:
            continue
        visited.add(node)
        frontier.extend((parent, distance + 1) for parent in parents.get(node, ()))
    return None


def build_review_inputs(
    groups: Sequence[SemanticGroup],
    evidence: Sequence[object],
    *,
    class_nodes: Sequence[str],
    recurrence: Sequence[float],
    ontology_parents: Mapping[str, Iterable[str]],
    minimum_group_size: int = 20,
    minimum_anchor_mass: float = 0.80,
    maximum_unknown_probability: float = 0.50,
) -> ReviewInputBundle:
    """Convert group evidence to complete lineage-anchor review inputs."""

    if len(groups) != len(evidence) or len(groups) != len(recurrence):
        raise ValueError("groups, evidence, and recurrence must align")
    node_order = tuple(sorted(set(map(str, class_nodes))))
    if not node_order:
        raise ValueError("class_nodes must be non-empty")
    node_index = {node: index for index, node in enumerate(node_order)}
    positive_dispersion = [group.dispersion for group in groups if group.dispersion > 0]
    dispersion_scale = median(positive_dispersion) if positive_dispersion else 1.0
    output: list[ReviewGroup] = []
    eligible: set[str] = set()
    lift: dict[str, int] = {}
    reasons_by_group: dict[str, tuple[str, ...]] = {}
    original_nodes: dict[str, str] = {}
    for group, item, stability in zip(groups, evidence, recurrence, strict=True):
        probabilities = np.zeros(len(node_order), dtype=np.float64)
        class_probability = tuple(float(value) for value in item.class_probabilities)
        if len(class_probability) != len(class_nodes):
            raise ValueError("class probabilities do not align with class nodes")
        for index, node in enumerate(class_nodes):
            probabilities[node_index[str(node)]] += class_probability[index]
        total = float(probabilities.sum())
        if total <= 0 or np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("group node probabilities are invalid")
        probabilities /= total
        proposed = min(
            node_order, key=lambda node: (-probabilities[node_index[node]], node)
        )
        anchor = str(item.anchor_id)
        distance = shortest_parent_distance(proposed, anchor, ontology_parents)
        quality = exp(-group.dispersion / dispersion_scale)
        priority = (
            float(item.anchor_mass)
            * (1.0 - float(item.unknown_probability))
            * float(stability)
            * quality
            / sqrt(group.size)
        )
        reasons: list[str] = []
        if group.size < minimum_group_size:
            reasons.append("group_below_minimum_size")
        if float(item.anchor_mass) < minimum_anchor_mass:
            reasons.append("anchor_mass_below_threshold")
        if float(item.unknown_probability) > maximum_unknown_probability:
            reasons.append("unknown_probability_above_threshold")
        if proposed != group.semantic_node:
            reasons.append("semantic_stratum_group_map_disagreement")
        if distance is None:
            reasons.append("credible_anchor_is_not_aggregate_map_ancestor")
        output.append(
            ReviewGroup(
                group_id=group.group_id,
                donor_id=group.donor_id,
                ontology_anchor=anchor,
                proposed_node=anchor,
                representation=tuple(float(sqrt(value)) for value in probabilities),
                group_size=group.size,
                quality_score=float(quality),
                stability_score=float(stability),
                review_priority=float(priority),
            )
        )
        original_nodes[group.group_id] = proposed
        reasons_by_group[group.group_id] = tuple(reasons)
        if not reasons:
            eligible.add(group.group_id)
            lift[group.group_id] = int(distance)
    return ReviewInputBundle(
        groups=tuple(output),
        eligible_group_ids=frozenset(eligible),
        ontology_lift_by_group=lift,
        forced_reasons_by_group=reasons_by_group,
        original_map_node_by_group=original_nodes,
    )
