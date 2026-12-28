"""Fail-closed outcome firewall for selector-facing scRIVE payloads."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "query_label",
        "query_labels",
        "author_label",
        "author_labels",
        "clusterfull",
        "cell_state",
        "cell_states",
        "heldout_label",
        "heldout_labels",
        "heldout_author_label",
        "heldout_expression",
        "heldout_marker",
        "heldout_markers",
        "is_rare",
        "rare_type",
        "rare_flag",
        "ground_truth",
        "oracle_response",
        "endpoint",
        "method_rank",
        "condition",
        "disease",
        "age",
        "sex",
        "source_embedding",
        "x_umap",
        "x_tsne",
    }
)
FORBIDDEN_KEY_FRAGMENTS = (
    "ground_truth",
    "query_outcome",
    "private_outcome",
    "heldout_marker",
    "source_embedding",
)
ALLOWED_QUERY_GROUP_FIELDS = frozenset(
    {
        "group_id",
        "candidate_id",
        "donor_id",
        "group_size",
        "cell_indices",
        "medoid_index",
        "centroid",
        "dispersion",
        "construction",
        "ontology_anchor",
        "anchor_id",
        "anchor_mass",
        "proposed_node",
        "representation",
        "class_probabilities",
        "branch_probabilities",
        "unknown_probability",
        "rare_lineage_score",
        "novelty_score",
        "quality_score",
        "stability_score",
        "review_priority",
    }
)


class OutcomeLeakageError(ValueError):
    """Raised when a selector-facing artifact exposes an outcome field."""


def _normalized(keys: Iterable[str]) -> set[str]:
    return {str(key).strip().casefold() for key in keys}


def assert_no_outcome_keys(keys: Iterable[str]) -> None:
    values = _normalized(keys)
    forbidden = sorted(values & FORBIDDEN_EXACT_KEYS)
    fragments = sorted(
        value
        for value in values
        if any(fragment in value for fragment in FORBIDDEN_KEY_FRAGMENTS)
    )
    failures = sorted(set(forbidden + fragments))
    if failures:
        raise OutcomeLeakageError(f"forbidden selector keys: {failures}")


def assert_safe_selector_payload(payload: Mapping[str, Any]) -> None:
    assert_no_outcome_keys(payload.keys())
    for value in payload.values():
        if isinstance(value, Mapping):
            assert_safe_selector_payload(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                if isinstance(item, Mapping):
                    assert_safe_selector_payload(item)


def assert_query_group_schema(keys: Iterable[str]) -> None:
    values = _normalized(keys)
    assert_no_outcome_keys(values)
    unexpected = sorted(values.difference(ALLOWED_QUERY_GROUP_FIELDS))
    if unexpected:
        raise OutcomeLeakageError(f"unregistered query-group keys: {unexpected}")
