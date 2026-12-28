"""Scale-robust local graph evidence with conditional boundary repair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from scrive_open.actions import CandidateEvidence
from scrive_open.candidates import CandidateGroup, candidate_centroids
from scrive_open.evidence import CandidateEvidenceBundle, cross_donor_geometry
from scrive_open.ontology import CellOntology


@dataclass(frozen=True)
class GraphReferenceEvidenceModel:
    class_names: tuple[str, ...]
    class_nodes: tuple[str, ...]
    prototypes: np.ndarray
    class_scales: np.ndarray
    class_counts: np.ndarray
    calibration_scores_sorted: np.ndarray
    temperature: float
    reference_vectors: np.ndarray
    reference_class_indices: np.ndarray
    k_neighbors: int
    class_balance_exponent: float
    distance_floor: float


def _validate_config(config: Mapping[str, object] | None) -> dict[str, float | int | str]:
    graph = dict((config or {}).get("neighbor_graph", config or {}))
    values: dict[str, float | int | str] = {
        "metric": str(graph.get("metric", "cosine")),
        "k_neighbors": int(graph.get("k_neighbors", 15)),
        "kernel": str(graph.get("kernel", "adaptive_exponential")),
        "class_balance_exponent": float(graph.get("class_balance_exponent", 0.25)),
        "distance_floor": float(graph.get("distance_floor", 1e-8)),
    }
    if values["metric"] != "cosine":
        raise ValueError("local graph evidence currently requires cosine distance")
    if values["kernel"] != "adaptive_exponential":
        raise ValueError("local graph evidence requires the frozen adaptive kernel")
    if int(values["k_neighbors"]) < 2:
        raise ValueError("k_neighbors must be at least two")
    if not 0.0 <= float(values["class_balance_exponent"]) <= 1.0:
        raise ValueError("class_balance_exponent must lie in [0, 1]")
    if float(values["distance_floor"]) <= 0:
        raise ValueError("distance_floor must be positive")
    return values


def _repair_branch_probability_rows(
    values: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Repair only finite one-ULP upper-bound violations."""

    array = np.asarray(values)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.floating):
        raise ValueError("branch probabilities must be a floating-point matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError("branch probabilities must be finite")
    if np.any(array < 0.0):
        raise ValueError("branch probabilities must be non-negative")
    affected = np.any(array > 1.0, axis=1)
    report: dict[str, object] = {
        "rows_total": int(len(array)),
        "rows_repaired": int(affected.sum()),
        "dtype": str(array.dtype),
        "maximum_upper_excess": (
            float(np.max(array[affected]) - 1.0) if np.any(affected) else 0.0
        ),
    }
    if not np.any(affected):
        return array, report
    one = np.asarray(1.0, dtype=array.dtype)
    upper_limit = float(np.nextafter(one, np.asarray(np.inf, dtype=array.dtype)))
    if float(np.max(array[affected])) > upper_limit:
        raise ValueError("branch probability exceeds the one-ULP repair boundary")
    repaired = array.copy()
    selected = np.asarray(repaired[affected], dtype=np.float64)
    selected = np.clip(selected, 0.0, 1.0)
    totals = selected.sum(axis=1, keepdims=True, dtype=np.float64)
    if np.any(totals <= 0.0):
        raise ValueError("repairable branch rows must have positive mass")
    selected /= totals
    selected = np.clip(selected, 0.0, 1.0)
    selected /= selected.sum(axis=1, keepdims=True, dtype=np.float64)
    repaired[affected] = selected.astype(array.dtype, copy=False)
    if np.any(repaired < 0.0) or np.any(repaired > 1.0):
        raise RuntimeError("conditional branch repair did not satisfy probability bounds")
    return repaired, report


def _neighbor_evidence(
    points: np.ndarray,
    model: GraphReferenceEvidenceModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query = np.asarray(points, dtype=np.float32)
    if query.ndim != 2 or query.shape[1] != model.reference_vectors.shape[1]:
        raise ValueError("query and reference representations are not aligned")
    k = min(model.k_neighbors, len(model.reference_vectors))
    neighbors = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    neighbors.fit(model.reference_vectors)
    distances, indices = neighbors.kneighbors(query, return_distance=True)
    bandwidth = np.maximum(distances[:, -1:], model.distance_floor)
    weights = np.exp(-distances / bandwidth)
    neighbor_classes = model.reference_class_indices[indices]
    balance = np.power(
        np.maximum(model.class_counts[neighbor_classes].astype(float), 1.0),
        -model.class_balance_exponent,
    )
    weights *= balance
    posterior = np.zeros((len(query), len(model.class_names)), dtype=np.float64)
    rows = np.repeat(np.arange(len(query)), k)
    np.add.at(posterior, (rows, neighbor_classes.ravel()), weights.ravel())
    posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1e-12)
    nonconformity = distances[:, -1].astype(np.float64)
    nearest = model.reference_vectors[indices[:, 0]]
    raw_euclidean = np.linalg.norm(query - nearest, axis=1)
    return posterior.astype(np.float32), nonconformity, raw_euclidean.astype(np.float32)


def fit_reference_evidence(
    reference_embedding: np.ndarray,
    reference_labels: Iterable[str],
    reference_donors: Iterable[str],
    calibration_embedding: np.ndarray,
    *,
    class_to_node: Mapping[str, str],
    temperature: float = 1.0,
    config: Mapping[str, object] | None = None,
) -> GraphReferenceEvidenceModel:
    """Fit local reference evidence without class-specific distance scaling."""

    settings = _validate_config(config)
    reference = np.asarray(reference_embedding, dtype=np.float32)
    calibration = np.asarray(calibration_embedding, dtype=np.float32)
    labels = np.asarray(list(reference_labels), dtype=str)
    donors = np.asarray(list(reference_donors), dtype=str)
    if reference.ndim != 2 or calibration.ndim != 2:
        raise ValueError("reference and calibration arrays must be matrices")
    if reference.shape[1] != calibration.shape[1]:
        raise ValueError("reference and calibration dimensions differ")
    if len(reference) != len(labels) or len(reference) != len(donors):
        raise ValueError("reference arrays have inconsistent lengths")
    if not len(reference):
        raise ValueError("reference data are empty")
    class_names = tuple(sorted(np.unique(labels)))
    missing = sorted(set(class_names) - set(class_to_node))
    if missing:
        raise ValueError(f"reference classes lack ontology mappings: {missing}")
    class_index = {name: index for index, name in enumerate(class_names)}
    reference_class_indices = np.asarray(
        [class_index[name] for name in labels], dtype=np.int64
    )
    counts = np.bincount(reference_class_indices, minlength=len(class_names)).astype(
        np.int64
    )
    prototypes: list[np.ndarray] = []
    for name in class_names:
        class_mask = labels == name
        class_points = reference[class_mask]
        class_donors = donors[class_mask]
        donor_means = np.vstack(
            [
                class_points[class_donors == donor].mean(axis=0)
                for donor in sorted(np.unique(class_donors))
            ]
        )
        prototypes.append(donor_means.mean(axis=0))
    provisional = GraphReferenceEvidenceModel(
        class_names=class_names,
        class_nodes=tuple(class_to_node[name] for name in class_names),
        prototypes=np.asarray(prototypes, dtype=np.float32),
        class_scales=np.ones(len(class_names), dtype=np.float32),
        class_counts=counts,
        calibration_scores_sorted=np.asarray([], dtype=np.float64),
        temperature=float(temperature),
        reference_vectors=reference,
        reference_class_indices=reference_class_indices,
        k_neighbors=int(settings["k_neighbors"]),
        class_balance_exponent=float(settings["class_balance_exponent"]),
        distance_floor=float(settings["distance_floor"]),
    )
    _, calibration_scores, _ = _neighbor_evidence(calibration, provisional)
    return GraphReferenceEvidenceModel(
        **{
            **provisional.__dict__,
            "calibration_scores_sorted": np.sort(calibration_scores),
        }
    )


def posterior_and_nonconformity(
    points: np.ndarray,
    model: GraphReferenceEvidenceModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    posterior, nonconformity, raw_distance = _neighbor_evidence(points, model)
    calibration = model.calibration_scores_sorted
    positions = np.searchsorted(calibration, nonconformity, side="left")
    greater_or_equal = len(calibration) - positions
    known_p = (1.0 + greater_or_equal) / (len(calibration) + 1.0)
    unknown = 1.0 - known_p
    return posterior, unknown.astype(np.float32), raw_distance


def build_candidate_evidence(
    groups: Sequence[CandidateGroup],
    model: GraphReferenceEvidenceModel,
    ontology: CellOntology,
    *,
    credible_mass: float,
    recurrence_knn: int,
    unknown_weights: Mapping[str, float],
    novelty_anchor_backoff_threshold: float = 0.5,
    novelty_anchor_backoff_levels: int = 1,
    epsilon: float = 1e-8,
    boundary_repair_report: dict[str, object] | None = None,
) -> CandidateEvidenceBundle:
    centers = candidate_centroids(groups)
    posterior, conformal_unknown, raw_reference_distance = posterior_and_nonconformity(
        centers, model
    )
    cross_distance, recurrence = cross_donor_geometry(
        centers, [group.donor_id for group in groups], k=recurrence_knn
    )
    ratio = raw_reference_distance / (
        raw_reference_distance + cross_distance + float(epsilon)
    )
    support_deficit = np.clip(2.0 * ratio - 1.0, 0.0, 1.0)
    recurrent_deficit = support_deficit * recurrence
    unknown = (
        float(unknown_weights["conformal_nonconformity"]) * conformal_unknown
        + float(unknown_weights["reference_support_deficit"]) * support_deficit
        + float(unknown_weights["cross_donor_recurrence"]) * recurrent_deficit
    )
    unknown = np.clip(unknown, 0.0, 1.0)

    branch_ids = tuple(sorted(set(model.class_nodes)))
    branch_index = {node: index for index, node in enumerate(branch_ids)}
    global_branch = np.zeros((len(groups), len(branch_ids)), dtype=np.float32)
    for class_index, node in enumerate(model.class_nodes):
        global_branch[:, branch_index[node]] += posterior[:, class_index]
    global_branch, repair_report = _repair_branch_probability_rows(global_branch)
    if boundary_repair_report is not None:
        boundary_repair_report.clear()
        boundary_repair_report.update(repair_report)
    inverse_frequency = 1.0 / np.sqrt(
        np.maximum(model.class_counts.astype(float), 1.0)
    )
    inverse_frequency /= inverse_frequency.max()
    rare_lineage = posterior @ inverse_frequency

    output: list[CandidateEvidence] = []
    for row, group in enumerate(groups):
        leaf_probabilities: dict[str, float] = {}
        for class_index, node in enumerate(model.class_nodes):
            leaf_probabilities[node] = leaf_probabilities.get(node, 0.0) + float(
                posterior[row, class_index]
            )
        anchor = ontology.credible_anchor(
            leaf_probabilities, credible_mass=credible_mass
        )
        if unknown[row] >= novelty_anchor_backoff_threshold:
            for _ in range(max(0, int(novelty_anchor_backoff_levels))):
                parents = ontology.parents[anchor]
                if not parents:
                    break
                anchor = min(
                    parents,
                    key=lambda node: (-ontology.depth.get(node, -1), node),
                )
        anchor_mass = sum(
            probability
            for node, probability in leaf_probabilities.items()
            if ontology.is_descendant(node, anchor)
        )
        output.append(
            CandidateEvidence(
                candidate_id=group.candidate_id,
                donor_id=group.donor_id,
                group_size=group.size,
                anchor_id=anchor,
                anchor_mass=float(np.clip(anchor_mass, 0.0, 1.0)),
                class_probabilities=tuple(float(value) for value in posterior[row]),
                branch_probabilities=tuple(float(value) for value in global_branch[row]),
                unknown_probability=float(unknown[row]),
                rare_lineage_score=float(np.clip(rare_lineage[row], 0.0, 1.0)),
                novelty_score=float(unknown[row]),
            )
        )
    return CandidateEvidenceBundle(
        evidence=tuple(output),
        global_branch_probabilities=global_branch,
        global_branch_ids=branch_ids,
        raw_reference_distance=np.asarray(raw_reference_distance, dtype=np.float32),
        cross_donor_distance=np.asarray(cross_distance, dtype=np.float32),
        recurrence=np.asarray(recurrence, dtype=np.float32),
    )
