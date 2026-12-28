"""Frozen post-GO outcome, bootstrap, unknown-state, and heldout metrics."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

from scrive.evaluation import GroupOutcome
from scrive.partition import ReviewAction
from scrive_open.ontology import CellOntology, normalize_cl_id


MISSING = "__SCRIVE_MISSING__"


@dataclass(frozen=True)
class QueueBootstrapResult:
    rare_auc: np.ndarray
    common_auc: np.ndarray


@dataclass(frozen=True)
class ContrastSummary:
    estimate_a: float
    estimate_b: float
    difference: float
    confidence_interval_low: float
    confidence_interval_high: float
    two_sided_p_value: float


@dataclass(frozen=True)
class UnknownStateMetrics:
    cell_count: int
    positive_count: int
    negative_count: int
    auroc: float
    auprc: float
    brier: float
    adaptive_ece: float
    status: str


@dataclass(frozen=True)
class PairCoherence:
    pair_count: int
    mean_cosine: float
    median_cosine: float
    values: tuple[float, ...]


@dataclass(frozen=True)
class PairBiologyRecord:
    action_id: str
    left_label: str
    right_label: str
    left_node: str
    right_node: str
    author_label_agreement: bool
    ontology_distance: int | None
    cell_weight: int
    status: str


@dataclass(frozen=True)
class PairBiologySummary:
    pair_count: int
    author_label_agreement_pair_count: int
    author_label_agreement_fraction: float
    cell_weighted_author_label_agreement_fraction: float
    ontology_evaluable_pair_count: int
    ontology_indeterminate_pair_count: int
    mean_ontology_distance: float
    median_ontology_distance: float
    cell_weighted_mean_ontology_distance: float
    maximum_ontology_distance: float


def normalize_label(value: object) -> str:
    return str(value).strip()


def build_group_outcomes(
    membership_rows: Sequence[Mapping[str, str]],
    selected_query_rows: Sequence[Mapping[str, str]],
    *,
    label_field: str,
) -> tuple[GroupOutcome, ...]:
    group_by_query_row = {
        int(row["query_row"]): str(row["group_id"]) for row in membership_rows
    }
    if len(group_by_query_row) != len(membership_rows):
        raise ValueError("query membership rows are duplicated")
    selected = {
        int(row["evaluation_query_row"]): row for row in selected_query_rows
    }
    if len(selected) != len(selected_query_rows) or set(selected) != set(group_by_query_row):
        raise ValueError("selected query outcomes and group membership are not aligned")
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for query_row in sorted(selected):
        label = normalize_label(selected[query_row][label_field])
        counts[group_by_query_row[query_row]][label] += 1
    if set(counts) != set(group_by_query_row.values()):
        raise ValueError("one or more semantic groups have no released cells")
    return tuple(
        GroupOutcome(
            group_id,
            tuple(sorted((label, int(count)) for label, count in values.items())),
        )
        for group_id, values in sorted(counts.items())
    )


def modal_label_to_ontology_node(
    population_rows: Sequence[Mapping[str, str]],
    *,
    label_field: str = "author_label",
    ontology_field: str = "canonical_ontology_term_id",
) -> dict[str, str]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in population_rows:
        label = normalize_label(row[label_field])
        raw_node = normalize_label(row[ontology_field])
        if not label or label == MISSING or not raw_node or raw_node == MISSING:
            continue
        node = normalize_cl_id(raw_node)
        if not node.startswith("CL:"):
            continue
        counts[label][node] += 1
    return {
        label: min(values, key=lambda node: (-values[node], node))
        for label, values in counts.items()
    }


def donor_bootstrap_weights(
    donors: Sequence[str], *, replicates: int, seed: int
) -> tuple[tuple[str, ...], np.ndarray]:
    unique = tuple(sorted(set(map(str, donors))))
    if len(unique) < 2:
        raise ValueError("donor-cluster bootstrap requires at least two donors")
    if int(replicates) < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(unique), size=(int(replicates), len(unique)))
    weights = np.zeros((int(replicates), len(unique)), dtype=np.int16)
    for donor_index in range(len(unique)):
        weights[:, donor_index] = np.sum(draws == donor_index, axis=1)
    if np.any(weights.sum(axis=1) != len(unique)):
        raise RuntimeError("donor bootstrap multiplicities do not preserve donor count")
    return unique, weights


def _action_tensors(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    group_to_donor: Mapping[str, str],
    donors: Sequence[str],
    labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    outcome_by_group = {outcome.group_id: outcome for outcome in outcomes}
    if set(outcome_by_group) != set(group_to_donor):
        raise ValueError("outcomes and group donors differ")
    donor_index = {donor: index for index, donor in enumerate(donors)}
    label_index = {label: index for index, label in enumerate(labels)}
    total = np.zeros((len(actions), len(donors)), dtype=np.int32)
    counts = np.zeros(
        (len(actions), len(labels), len(donors)), dtype=np.int32
    )
    emitted: list[str] = []
    for action_index, action in enumerate(actions):
        for group_id in action.group_ids:
            emitted.append(group_id)
            outcome = outcome_by_group[group_id]
            donor = donor_index[str(group_to_donor[group_id])]
            total[action_index, donor] += outcome.total_cells
            for label, count in outcome.label_counts:
                if label in label_index:
                    counts[action_index, label_index[label], donor] += int(count)
    if set(emitted) != set(outcome_by_group) or len(emitted) != len(set(emitted)):
        raise ValueError("action plan does not cover outcomes exactly once")
    return total, counts


def _normalized_auc(budgets: Sequence[float], values: np.ndarray) -> np.ndarray:
    x = np.asarray((0.0, *map(float, budgets)), dtype=float)
    y = np.concatenate(
        (np.zeros((len(values), 1), dtype=float), values.astype(float)), axis=1
    )
    return np.trapezoid(y, x=x, axis=1) / x[-1]


def queue_bootstrap_auc(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    group_to_donor: Mapping[str, str],
    *,
    donors: Sequence[str],
    donor_weights: np.ndarray,
    primary_rare_labels: Sequence[str],
    common_labels: Sequence[str],
    directfine_action_count: int,
    budget_fractions: Sequence[float],
    chunk_size: int = 64,
) -> QueueBootstrapResult:
    rare = tuple(sorted(set(map(str, primary_rare_labels))))
    common = tuple(sorted(set(map(str, common_labels))))
    labels = tuple(dict.fromkeys((*rare, *common)))
    if not rare:
        nan = np.full(len(donor_weights), np.nan, dtype=np.float64)
        return QueueBootstrapResult(nan, nan.copy())
    total_tensor, label_tensor = _action_tensors(
        actions, outcomes, group_to_donor, donors, labels
    )
    rare_indices = np.asarray([labels.index(label) for label in rare], dtype=int)
    common_indices = np.asarray([labels.index(label) for label in common], dtype=int)
    action_budgets = tuple(
        min(len(actions), max(1, int(np.ceil(float(value) * directfine_action_count))))
        for value in budget_fractions
    )
    rare_output = np.empty(len(donor_weights), dtype=np.float64)
    common_output = np.empty(len(donor_weights), dtype=np.float64)
    for start in range(0, len(donor_weights), int(chunk_size)):
        stop = min(len(donor_weights), start + int(chunk_size))
        weights = donor_weights[start:stop].astype(np.int32, copy=False)
        totals = np.einsum("ad,bd->ba", total_tensor, weights, optimize=True)
        counts = np.einsum("ald,bd->bal", label_tensor, weights, optimize=True)
        resolved = (counts >= 5) & (
            counts >= 0.50 * totals[:, :, None]
        ) & (totals[:, :, None] > 0)
        rare_curves = np.stack(
            [
                resolved[:, :budget, rare_indices].any(axis=1).mean(axis=1)
                for budget in action_budgets
            ],
            axis=1,
        )
        if len(common_indices):
            common_curves = np.stack(
                [
                    resolved[:, :budget, common_indices]
                    .any(axis=1)
                    .mean(axis=1)
                    for budget in action_budgets
                ],
                axis=1,
            )
        else:
            common_curves = np.ones_like(rare_curves)
        rare_output[start:stop] = _normalized_auc(budget_fractions, rare_curves)
        common_output[start:stop] = _normalized_auc(
            budget_fractions, common_curves
        )
    return QueueBootstrapResult(rare_output, common_output)


def summarize_contrast(
    estimate_a: float,
    estimate_b: float,
    differences: np.ndarray,
) -> ContrastSummary:
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or np.any(~np.isfinite(values)):
        raise ValueError("contrast replicates must be a finite vector")
    low, high = np.quantile(values, (0.025, 0.975), method="linear")
    lower_tail = (np.count_nonzero(values <= 0.0) + 1) / (len(values) + 1)
    upper_tail = (np.count_nonzero(values >= 0.0) + 1) / (len(values) + 1)
    return ContrastSummary(
        estimate_a=float(estimate_a),
        estimate_b=float(estimate_b),
        difference=float(estimate_a - estimate_b),
        confidence_interval_low=float(low),
        confidence_interval_high=float(high),
        two_sided_p_value=float(min(1.0, 2.0 * min(lower_tail, upper_tail))),
    )


def adaptive_equal_frequency_ece(
    truth: Sequence[int], probability: Sequence[float], *, bins: int = 10
) -> float:
    y = np.asarray(truth, dtype=float)
    score = np.asarray(probability, dtype=float)
    if len(y) != len(score) or not len(y):
        raise ValueError("calibration inputs must be non-empty and aligned")
    if np.any(~np.isfinite(score)) or np.any((score < 0) | (score > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    ordered = np.argsort(score, kind="stable")
    total = len(y)
    value = 0.0
    for indices in np.array_split(ordered, min(int(bins), total)):
        if not len(indices):
            continue
        value += len(indices) / total * abs(
            float(np.mean(score[indices])) - float(np.mean(y[indices]))
        )
    return float(value)


def evaluate_unknown_state(
    truth: Sequence[int], probability: Sequence[float], *, ece_bins: int = 10
) -> UnknownStateMetrics:
    y = np.asarray(truth, dtype=np.int8)
    score = np.asarray(probability, dtype=float)
    if len(y) != len(score) or np.any(~np.isin(y, (0, 1))):
        raise ValueError("unknown-state inputs are invalid")
    positive = int(y.sum())
    negative = int(len(y) - positive)
    brier = float(np.mean(np.square(score - y))) if len(y) else float("nan")
    ece = (
        adaptive_equal_frequency_ece(y, score, bins=ece_bins)
        if len(y)
        else float("nan")
    )
    if not positive or not negative:
        return UnknownStateMetrics(
            cell_count=len(y),
            positive_count=positive,
            negative_count=negative,
            auroc=float("nan"),
            auprc=float("nan"),
            brier=brier,
            adaptive_ece=ece,
            status="NOT_ESTIMABLE_SINGLE_CLASS",
        )
    return UnknownStateMetrics(
        cell_count=len(y),
        positive_count=positive,
        negative_count=negative,
        auroc=float(roc_auc_score(y, score)),
        auprc=float(average_precision_score(y, score)),
        brier=brier,
        adaptive_ece=ece,
        status="ESTIMABLE",
    )


def heldout_group_profiles(
    query_counts: sparse.spmatrix,
    membership_rows: Sequence[Mapping[str, str]],
) -> tuple[tuple[str, ...], sparse.csr_matrix]:
    matrix = sparse.csr_matrix(query_counts, dtype=np.float64, copy=False)
    if matrix.shape[0] != len(membership_rows):
        raise ValueError("heldout query counts and membership rows differ")
    ordered_rows = sorted(membership_rows, key=lambda row: int(row["query_row"]))
    if [int(row["query_row"]) for row in ordered_rows] != list(range(len(ordered_rows))):
        raise ValueError("query membership order is not contiguous")
    group_ids = tuple(sorted({str(row["group_id"]) for row in ordered_rows}))
    group_index = {group_id: index for index, group_id in enumerate(group_ids)}
    rows = np.asarray([group_index[row["group_id"]] for row in ordered_rows], dtype=int)
    assignment = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, np.arange(len(rows)))),
        shape=(len(group_ids), len(rows)),
    )
    profiles = (assignment @ matrix).tocsr()
    totals = np.asarray(profiles.sum(axis=1)).ravel()
    positive = totals > 0
    scales = np.zeros(len(totals), dtype=np.float64)
    scales[positive] = 10_000.0 / totals[positive]
    profiles = sparse.diags(scales) @ profiles
    np.log1p(profiles.data, out=profiles.data)
    profiles.eliminate_zeros()
    profiles.sort_indices()
    return group_ids, profiles.tocsr()


def evaluate_pair_coherence(
    actions: Sequence[ReviewAction],
    group_ids: Sequence[str],
    profiles: sparse.csr_matrix,
) -> PairCoherence:
    index = {group_id: position for position, group_id in enumerate(group_ids)}
    if profiles.shape[0] != len(index):
        raise ValueError("heldout profiles and group IDs differ")
    norms = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
    values: list[float] = []
    for action in actions:
        if action.action_type != "pair":
            continue
        if len(action.group_ids) != 2:
            raise ValueError("pair action does not contain two groups")
        left, right = (index[group_id] for group_id in action.group_ids)
        denominator = float(norms[left] * norms[right])
        similarity = (
            0.0
            if denominator <= 0
            else float(profiles[left].multiply(profiles[right]).sum() / denominator)
        )
        values.append(float(np.clip(similarity, 0.0, 1.0)))
    if not values:
        return PairCoherence(0, float("nan"), float("nan"), ())
    return PairCoherence(
        pair_count=len(values),
        mean_cosine=float(np.mean(values)),
        median_cosine=float(np.median(values)),
        values=tuple(values),
    )


def shortest_ontology_distance(
    ontology: CellOntology, left: str, right: str
) -> int | None:
    left_node = ontology.require_node(left)
    right_node = ontology.require_node(right)
    if left_node == right_node:
        return 0
    queue = deque([(left_node, 0)])
    seen = {left_node}
    while queue:
        node, distance = queue.popleft()
        neighbors = ontology.parents[node] | ontology.children[node]
        for neighbor in sorted(neighbors):
            if neighbor == right_node:
                return distance + 1
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def evaluate_pair_biology(
    actions: Sequence[ReviewAction],
    outcomes: Sequence[GroupOutcome],
    *,
    label_to_ontology_node: Mapping[str, str],
    ontology: CellOntology,
) -> tuple[PairBiologySummary, tuple[PairBiologyRecord, ...]]:
    outcome_by_group = {outcome.group_id: outcome for outcome in outcomes}
    if len(outcome_by_group) != len(outcomes):
        raise ValueError("group outcomes are duplicated")
    records: list[PairBiologyRecord] = []
    distance_cache: dict[tuple[str, str], int | None] = {}
    for action in actions:
        if action.action_type != "pair":
            continue
        if len(action.group_ids) != 2 or any(
            group_id not in outcome_by_group for group_id in action.group_ids
        ):
            raise ValueError("pair action and group outcomes are not aligned")
        left_label, right_label = (
            outcome_by_group[group_id].dominant_label
            for group_id in action.group_ids
        )
        left_node = str(label_to_ontology_node.get(left_label, ""))
        right_node = str(label_to_ontology_node.get(right_label, ""))
        if not left_node or not right_node:
            distance = None
            status = "INDETERMINATE_ONTOLOGY_MAPPING"
        else:
            key = tuple(sorted((left_node, right_node)))
            if key not in distance_cache:
                distance_cache[key] = shortest_ontology_distance(
                    ontology, left_node, right_node
                )
            distance = distance_cache[key]
            status = (
                "EVALUABLE"
                if distance is not None
                else "INDETERMINATE_DISCONNECTED_ONTOLOGY"
            )
        records.append(
            PairBiologyRecord(
                action_id=action.action_id,
                left_label=left_label,
                right_label=right_label,
                left_node=left_node,
                right_node=right_node,
                author_label_agreement=left_label == right_label,
                ontology_distance=distance,
                cell_weight=int(action.cell_count),
                status=status,
            )
        )
    if not records:
        return (
            PairBiologySummary(
                pair_count=0,
                author_label_agreement_pair_count=0,
                author_label_agreement_fraction=float("nan"),
                cell_weighted_author_label_agreement_fraction=float("nan"),
                ontology_evaluable_pair_count=0,
                ontology_indeterminate_pair_count=0,
                mean_ontology_distance=float("nan"),
                median_ontology_distance=float("nan"),
                cell_weighted_mean_ontology_distance=float("nan"),
                maximum_ontology_distance=float("nan"),
            ),
            (),
        )
    total_weight = sum(record.cell_weight for record in records)
    agreement_count = sum(record.author_label_agreement for record in records)
    agreement_weight = sum(
        record.cell_weight for record in records if record.author_label_agreement
    )
    evaluable = [record for record in records if record.ontology_distance is not None]
    distances = np.asarray(
        [int(record.ontology_distance) for record in evaluable], dtype=float
    )
    distance_weights = np.asarray(
        [record.cell_weight for record in evaluable], dtype=float
    )
    summary = PairBiologySummary(
        pair_count=len(records),
        author_label_agreement_pair_count=agreement_count,
        author_label_agreement_fraction=agreement_count / len(records),
        cell_weighted_author_label_agreement_fraction=(
            float("nan") if not total_weight else agreement_weight / total_weight
        ),
        ontology_evaluable_pair_count=len(evaluable),
        ontology_indeterminate_pair_count=len(records) - len(evaluable),
        mean_ontology_distance=(
            float("nan") if not len(distances) else float(np.mean(distances))
        ),
        median_ontology_distance=(
            float("nan") if not len(distances) else float(np.median(distances))
        ),
        cell_weighted_mean_ontology_distance=(
            float("nan")
            if not len(distances) or float(distance_weights.sum()) <= 0.0
            else float(np.average(distances, weights=distance_weights))
        ),
        maximum_ontology_distance=(
            float("nan") if not len(distances) else float(np.max(distances))
        ),
    )
    return summary, tuple(records)
