"""Deterministic donor-local metacell and singleton construction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import ceil
from typing import Iterable

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass(frozen=True)
class CandidateGroup:
    candidate_id: str
    donor_id: str
    cell_indices: tuple[int, ...]
    medoid_index: int
    centroid: tuple[float, ...]
    dispersion: float
    construction: str

    @property
    def size(self) -> int:
        return len(self.cell_indices)


def _stable_seed(master_seed: int, *parts: str) -> int:
    payload = "\x1f".join([str(master_seed), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _cluster_indices(
    embedding: np.ndarray,
    global_indices: np.ndarray,
    *,
    n_clusters: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=3,
        batch_size=min(4096, max(256, len(global_indices))),
        max_iter=100,
        reassignment_ratio=0.0,
    )
    local = embedding[global_indices]
    labels = model.fit_predict(local)
    distances = np.linalg.norm(local - model.cluster_centers_[labels], axis=1)
    return labels.astype(int), distances.astype(float)


def _split_oversized(
    embedding: np.ndarray,
    indices: np.ndarray,
    *,
    target_size: int,
    maximum_size: int,
    seed: int,
) -> list[np.ndarray]:
    if len(indices) <= maximum_size:
        return [np.sort(indices)]
    n_clusters = max(2, ceil(len(indices) / target_size))
    labels, _ = _cluster_indices(
        embedding,
        indices,
        n_clusters=n_clusters,
        seed=seed,
    )
    output: list[np.ndarray] = []
    for cluster_id in range(n_clusters):
        members = indices[labels == cluster_id]
        if not len(members):
            continue
        if len(members) > maximum_size:
            order = np.lexsort((members, embedding[members, 0]))
            ordered = members[order]
            for start in range(0, len(ordered), maximum_size):
                output.append(np.sort(ordered[start : start + maximum_size]))
        else:
            output.append(np.sort(members))
    return output


def build_donor_local_groups(
    embedding: np.ndarray,
    donor_ids: Iterable[str],
    *,
    target_size: int = 48,
    minimum_size: int = 5,
    maximum_size: int = 64,
    singleton_distance_quantile: float = 0.995,
    master_seed: int = 20260821,
) -> tuple[CandidateGroup, ...]:
    """Partition each donor independently without reading biological labels."""

    coordinates = np.asarray(embedding, dtype=np.float32)
    donors = np.asarray(list(donor_ids), dtype=str)
    if coordinates.ndim != 2 or len(coordinates) != len(donors):
        raise ValueError("embedding and donor_ids must have aligned rows.")
    if target_size < minimum_size or maximum_size < target_size:
        raise ValueError("Require minimum_size <= target_size <= maximum_size.")
    if not 0.5 < singleton_distance_quantile < 1.0:
        raise ValueError("singleton_distance_quantile must lie in (0.5, 1).")
    if np.any(~np.isfinite(coordinates)):
        raise ValueError("embedding contains non-finite coordinates.")

    pending: list[tuple[str, np.ndarray, str]] = []
    for donor_id in sorted(np.unique(donors)):
        donor_indices = np.flatnonzero(donors == donor_id)
        if len(donor_indices) <= maximum_size:
            pending.append((donor_id, donor_indices, "donor_compact"))
            continue
        n_clusters = max(1, ceil(len(donor_indices) / target_size))
        labels, distances = _cluster_indices(
            coordinates,
            donor_indices,
            n_clusters=n_clusters,
            seed=_stable_seed(master_seed, donor_id, "primary"),
        )
        cutoff = float(np.quantile(distances, singleton_distance_quantile))
        outlier_mask = distances > cutoff
        for cell_index in np.sort(donor_indices[outlier_mask]):
            pending.append((donor_id, np.array([cell_index]), "retained_outlier_singleton"))
        for cluster_id in range(n_clusters):
            members = donor_indices[(labels == cluster_id) & ~outlier_mask]
            if not len(members):
                continue
            pieces = _split_oversized(
                coordinates,
                members,
                target_size=target_size,
                maximum_size=maximum_size,
                seed=_stable_seed(master_seed, donor_id, "split", str(cluster_id)),
            )
            for piece in pieces:
                if len(piece) < minimum_size:
                    for cell_index in piece:
                        pending.append(
                            (donor_id, np.array([cell_index]), "retained_small_singleton")
                        )
                else:
                    pending.append((donor_id, piece, "donor_local_metacell"))

    groups: list[CandidateGroup] = []
    pending.sort(key=lambda row: (row[0], int(np.min(row[1])), row[2]))
    for ordinal, (donor_id, indices, construction) in enumerate(pending):
        local = coordinates[indices]
        centroid = local.mean(axis=0)
        distances = np.linalg.norm(local - centroid, axis=1)
        medoid_local = int(np.argmin(distances))
        medoid_index = int(indices[medoid_local])
        dispersion = float(np.sqrt(np.mean(distances**2)))
        groups.append(
            CandidateGroup(
                candidate_id=f"{donor_id}::M{ordinal:07d}",
                donor_id=str(donor_id),
                cell_indices=tuple(int(value) for value in np.sort(indices)),
                medoid_index=medoid_index,
                centroid=tuple(float(value) for value in centroid),
                dispersion=dispersion,
                construction=construction,
            )
        )
    covered = sorted(index for group in groups for index in group.cell_indices)
    if covered != list(range(len(coordinates))):
        raise RuntimeError("Candidate groups do not form an exact cell partition.")
    return tuple(groups)


def candidate_centroids(groups: Iterable[CandidateGroup]) -> np.ndarray:
    return np.asarray([group.centroid for group in groups], dtype=np.float32)

