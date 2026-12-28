"""Donor-balanced reference evidence and open-state support deficit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .actions import Action, CandidateEvidence, choose_question
from .candidates import CandidateGroup, candidate_centroids
from .ontology import CellOntology


@dataclass(frozen=True)
class ReferenceEvidenceModel:
    class_names: tuple[str, ...]
    class_nodes: tuple[str, ...]
    prototypes: np.ndarray
    class_scales: np.ndarray
    class_counts: np.ndarray
    calibration_scores_sorted: np.ndarray
    temperature: float


@dataclass(frozen=True)
class CandidateEvidenceBundle:
    evidence: tuple[CandidateEvidence, ...]
    global_branch_probabilities: np.ndarray
    global_branch_ids: tuple[str, ...]
    raw_reference_distance: np.ndarray
    cross_donor_distance: np.ndarray
    recurrence: np.ndarray


def _pairwise_euclidean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_sq = np.sum(left * left, axis=1, keepdims=True)
    right_sq = np.sum(right * right, axis=1, keepdims=True).T
    squared = np.maximum(left_sq + right_sq - 2.0 * left @ right.T, 0.0)
    return np.sqrt(squared, dtype=np.float64)


def _distance_matrix_chunked(
    points: np.ndarray,
    prototypes: np.ndarray,
    *,
    chunk_size: int = 16384,
) -> np.ndarray:
    output = np.empty((len(points), len(prototypes)), dtype=np.float32)
    for start in range(0, len(points), chunk_size):
        stop = min(len(points), start + chunk_size)
        output[start:stop] = _pairwise_euclidean(points[start:stop], prototypes)
    return output


def fit_reference_evidence(
    reference_embedding: np.ndarray,
    reference_labels: Iterable[str],
    reference_donors: Iterable[str],
    calibration_embedding: np.ndarray,
    *,
    class_to_node: Mapping[str, str],
    temperature: float = 1.0,
) -> ReferenceEvidenceModel:
    """Fit equal-donor prototypes and a label-free-at-inference score calibration."""

    reference = np.asarray(reference_embedding, dtype=np.float32)
    labels = np.asarray(list(reference_labels), dtype=str)
    donors = np.asarray(list(reference_donors), dtype=str)
    calibration = np.asarray(calibration_embedding, dtype=np.float32)
    if reference.ndim != 2 or calibration.ndim != 2 or reference.shape[1] != calibration.shape[1]:
        raise ValueError("Reference and calibration embeddings must have aligned dimensions.")
    if len(reference) != len(labels) or len(reference) != len(donors):
        raise ValueError("Reference arrays have inconsistent lengths.")
    class_names = tuple(sorted(np.unique(labels)))
    missing = sorted(set(class_names) - set(class_to_node))
    if missing:
        raise ValueError(f"Known reference classes lack ontology mappings: {missing}")

    prototypes = []
    scales = []
    counts = []
    for class_name in class_names:
        class_mask = labels == class_name
        class_points = reference[class_mask]
        class_donors = donors[class_mask]
        donor_means = np.vstack(
            [class_points[class_donors == donor].mean(axis=0) for donor in sorted(np.unique(class_donors))]
        )
        prototype = donor_means.mean(axis=0)
        distances = np.linalg.norm(class_points - prototype, axis=1)
        positive = distances[distances > 0]
        scale = float(np.median(positive)) if len(positive) else 1.0
        prototypes.append(prototype)
        scales.append(max(scale, 1e-6))
        counts.append(int(class_mask.sum()))
    prototype_array = np.asarray(prototypes, dtype=np.float32)
    scale_array = np.asarray(scales, dtype=np.float32)
    calibration_distances = _distance_matrix_chunked(calibration, prototype_array)
    standardized = calibration_distances / scale_array[None, :]
    calibration_scores = np.min(standardized, axis=1)
    return ReferenceEvidenceModel(
        class_names=class_names,
        class_nodes=tuple(class_to_node[name] for name in class_names),
        prototypes=prototype_array,
        class_scales=scale_array,
        class_counts=np.asarray(counts, dtype=np.int64),
        calibration_scores_sorted=np.sort(calibration_scores.astype(np.float64)),
        temperature=float(temperature),
    )


def posterior_and_nonconformity(
    points: np.ndarray,
    model: ReferenceEvidenceModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances = _distance_matrix_chunked(np.asarray(points, dtype=np.float32), model.prototypes)
    standardized = distances / model.class_scales[None, :]
    logits = -0.5 * standardized**2 / max(model.temperature, 1e-8)
    logits -= logits.max(axis=1, keepdims=True)
    posterior = np.exp(logits)
    posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1e-12)
    nonconformity = standardized.min(axis=1)
    calibration = model.calibration_scores_sorted
    positions = np.searchsorted(calibration, nonconformity, side="left")
    greater_or_equal = len(calibration) - positions
    known_p = (1.0 + greater_or_equal) / (len(calibration) + 1.0)
    unknown = 1.0 - known_p
    return posterior.astype(np.float32), unknown.astype(np.float32), distances.min(axis=1)


def cross_donor_geometry(
    centers: np.ndarray,
    donor_ids: Sequence[str],
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.asarray(centers, dtype=np.float32)
    donors = np.asarray(donor_ids, dtype=str)
    if len(centers) <= 1:
        return np.ones(len(centers), dtype=np.float32), np.zeros(len(centers), dtype=np.float32)
    search_k = min(len(centers), max(k * 6 + 1, 32))
    neighbors = NearestNeighbors(n_neighbors=search_k, metric="euclidean", algorithm="auto")
    neighbors.fit(centers)
    distances, indices = neighbors.kneighbors(centers, return_distance=True)
    cross_distance = np.empty(len(centers), dtype=np.float32)
    recurrence = np.empty(len(centers), dtype=np.float32)
    for row in range(len(centers)):
        keep = [
            position
            for position in range(1, search_k)
            if donors[indices[row, position]] != donors[row]
        ][:k]
        if keep:
            values = distances[row, keep]
            cross_distance[row] = float(np.median(values))
            unique_donors = len(set(donors[indices[row, position]] for position in keep))
            recurrence[row] = min(1.0, unique_donors / 3.0)
        else:
            cross_distance[row] = float(np.median(distances[row, 1:])) if search_k > 1 else 1.0
            recurrence[row] = 0.0
    finite_positive = cross_distance[np.isfinite(cross_distance) & (cross_distance > 0)]
    fallback = float(np.median(finite_positive)) if len(finite_positive) else 1.0
    cross_distance[~np.isfinite(cross_distance) | (cross_distance <= 0)] = fallback
    attenuation = np.exp(-cross_distance / max(fallback, 1e-8))
    recurrence *= attenuation.astype(np.float32)
    return cross_distance, recurrence


def build_candidate_evidence(
    groups: Sequence[CandidateGroup],
    model: ReferenceEvidenceModel,
    ontology: CellOntology,
    *,
    credible_mass: float,
    recurrence_knn: int,
    unknown_weights: Mapping[str, float],
    novelty_anchor_backoff_threshold: float = 0.5,
    novelty_anchor_backoff_levels: int = 1,
    epsilon: float = 1e-8,
) -> CandidateEvidenceBundle:
    centers = candidate_centroids(groups)
    posterior, conformal_unknown, raw_reference_distance = posterior_and_nonconformity(centers, model)
    cross_distance, recurrence = cross_donor_geometry(
        centers,
        [group.donor_id for group in groups],
        k=recurrence_knn,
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

    inverse_frequency = 1.0 / np.sqrt(np.maximum(model.class_counts.astype(float), 1.0))
    inverse_frequency /= inverse_frequency.max()
    rare_lineage = posterior @ inverse_frequency
    output = []
    for row, group in enumerate(groups):
        leaf_probabilities: dict[str, float] = {}
        for class_index, node in enumerate(model.class_nodes):
            leaf_probabilities[node] = leaf_probabilities.get(node, 0.0) + float(
                posterior[row, class_index]
            )
        anchor = ontology.credible_anchor(
            leaf_probabilities,
            credible_mass=credible_mass,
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


def evidence_to_actions(
    bundle: CandidateEvidenceBundle,
    *,
    costs: Mapping[str, float],
    value_weights: Mapping[str, float],
    risk_floor: float = 0.05,
) -> tuple[Action, ...]:
    if risk_floor <= 0:
        raise ValueError("risk_floor must be positive.")
    actions = []
    for evidence, branch_probabilities in zip(
        bundle.evidence,
        bundle.global_branch_probabilities,
    ):
        choice = choose_question(evidence, costs=costs, value_weights=value_weights)
        actions.append(
            Action(
                action_id=f"{evidence.candidate_id}::{choice.question_type}::{choice.anchor_id}",
                candidate_id=evidence.candidate_id,
                donor_id=evidence.donor_id,
                question_type=choice.question_type,
                anchor_id=choice.anchor_id,
                cost=choice.cost,
                mass=float(evidence.group_size * (risk_floor + evidence.novelty_score)),
                novelty=evidence.novelty_score,
                information=choice.expected_information,
                branch_probabilities=tuple(float(value) for value in branch_probabilities),
            )
        )
    return tuple(actions)

