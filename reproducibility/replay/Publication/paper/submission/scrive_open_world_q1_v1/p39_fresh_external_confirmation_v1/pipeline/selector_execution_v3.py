"""v3 selector assembly with partial, resolvable reference-label coverage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse

from pipeline.scrive_execution_v1 import (
    build_semantic_groups,
    fit_label_blind_representation,
)
from pipeline.selector_execution_v1 import (
    OutcomeBlindSelectorState,
    build_review_state_from_semantic_groups,
    map_posterior_to_nodes,
)
from scrive.evidence import fit_reference_evidence, posterior_and_nonconformity
from scrive_open.ontology import CellOntology


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_POLICY = ROOT / "config" / "reference_label_resolution_v3.json"
REFERENCE_GATE = json.loads(REFERENCE_POLICY.read_text(encoding="utf-8"))[
    "absolute_applicability_gate"
]
MINIMUM_RESOLVABLE_REFERENCE_CELLS = int(
    REFERENCE_GATE["minimum_resolvable_reference_cells"]
)
MINIMUM_RESOLVABLE_REFERENCE_CLASSES = int(
    REFERENCE_GATE["minimum_resolvable_reference_classes"]
)
MINIMUM_RESOLVABLE_REFERENCE_DONORS = int(
    REFERENCE_GATE["minimum_resolvable_reference_donors"]
)


def build_outcome_blind_selector_state_v3(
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
    if set(role_values) != {"reference", "calibration", "query"}:
        raise ValueError("selector roles are incomplete or unexpected")
    full_reference = set(map(int, np.flatnonzero(role_values == "reference")))
    supplied_reference = set(map(int, reference_node_by_analysis_row))
    if not supplied_reference.issubset(full_reference):
        raise ValueError("reference labels include a non-reference analysis row")
    resolved_reference = {
        int(index): str(node)
        for index, node in reference_node_by_analysis_row.items()
        if str(node) in ontology.nodes
    }
    labeled_reference = set(resolved_reference)
    if len(labeled_reference) < MINIMUM_RESOLVABLE_REFERENCE_CELLS:
        raise RuntimeError("resolvable reference-cell gate failed")
    reference_indices = np.asarray(sorted(labeled_reference), dtype=np.int64)
    reference_nodes = tuple(
        resolved_reference[int(index)] for index in reference_indices
    )
    if len(set(reference_nodes)) < MINIMUM_RESOLVABLE_REFERENCE_CLASSES:
        raise RuntimeError("resolvable reference-class gate failed")
    if len(set(donors[reference_indices])) < MINIMUM_RESOLVABLE_REFERENCE_DONORS:
        raise RuntimeError("resolvable reference-donor gate failed")
    representation = fit_label_blind_representation(
        counts,
        feature_ids,
        feature_count=int(representation_config["feature_count"]),
        n_components=int(representation_config["latent_components"]),
        random_state=int(representation_config["random_state"]),
    )
    calibration_indices = np.flatnonzero(role_values == "calibration")
    query_indices = np.flatnonzero(role_values == "query")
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
