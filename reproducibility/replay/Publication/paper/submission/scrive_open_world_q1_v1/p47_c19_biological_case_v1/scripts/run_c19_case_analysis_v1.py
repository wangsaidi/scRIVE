"""Run the frozen C19 exploratory label-rank and held-out-expression analysis."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent
P43 = Q1_ROOT / "p43_fresh_external_validation_oral_v1"
PLAN_ROOT = P43 / "data" / "selector_plans_v1"
PRIVATE_ROOT = P43 / "data" / "private_outcomes_v3"
EVALUATION_ROOT = P43 / "artifacts" / "sealed_outcome_evaluation_v1"
DOWNLOAD_RECEIPT = P43 / "artifacts" / "source_download_v1" / "datasets" / "C19.json"
PROTOCOL = ROOT / "C19_CASE_ANALYSIS_PROTOCOL.md"
OUTPUT = ROOT / "artifacts" / "c19_case_analysis_v1"
STAGE = ROOT / "artifacts" / ".c19_case_analysis_v1.staging"
UNITS = tuple(f"C19_F{index}" for index in range(1, 5))
METHODS = (
    "scRIVE",
    "FacilityLocation",
    "DirectFine",
    "EntropyQueue",
    "CoreSetKCenter",
    "GreedyLargest",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            with pd.io.common.get_handle(zipped, mode="w", encoding="utf-8").handle as text:
                frame.to_csv(text, sep="\t", index=False, lineterminator="\n")


def verify_manifest(root: Path, manifest_name: str) -> dict[str, Any]:
    manifest = read_json(root / manifest_name)
    for relative, expected in manifest["files"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"frozen file changed: {path}")
    return manifest


def verify_inputs() -> dict[str, object]:
    plan_hashes: dict[str, str] = {}
    private_hashes: dict[str, str] = {}
    for unit in UNITS:
        plan_manifest = PLAN_ROOT / unit / "unit_manifest.json"
        private_manifest = PRIVATE_ROOT / unit / "private_manifest.json"
        verify_manifest(PLAN_ROOT / unit, "unit_manifest.json")
        verify_manifest(PRIVATE_ROOT / unit, "private_manifest.json")
        plan_hashes[unit] = sha256(plan_manifest)
        private_hashes[unit] = sha256(private_manifest)
    download = read_json(DOWNLOAD_RECEIPT)
    h5ad_path = P43 / str(download["relative_path"])
    if sha256(h5ad_path) != download["sha256"]:
        raise RuntimeError("C19 H5AD hash changed")
    return {
        "plan_manifest_sha256": plan_hashes,
        "private_manifest_sha256": private_hashes,
        "h5ad_path": h5ad_path,
        "h5ad_sha256": download["sha256"],
    }


def selected_outcomes(unit: str) -> pd.DataFrame:
    population = pd.read_csv(
        PRIVATE_ROOT / unit / "query_population_outcomes.tsv.gz", sep="\t"
    )
    selected = population.loc[population["selected_for_evaluation"].eq(1)].copy()
    selected["evaluation_query_row"] = selected["evaluation_query_row"].astype(int)
    selected = selected.sort_values("evaluation_query_row")
    if selected["evaluation_query_row"].tolist() != list(range(8000)):
        raise RuntimeError(f"evaluation-row contract changed: {unit}")
    membership = pd.read_csv(
        PLAN_ROOT / unit / "query_group_membership.tsv.gz", sep="\t"
    )
    merged = membership.merge(
        selected[
            [
                "evaluation_query_row",
                "cell_id",
                "donor_id",
                "author_label",
                "canonical_label",
            ]
        ],
        left_on="query_row",
        right_on="evaluation_query_row",
        suffixes=("_selector", "_outcome"),
        validate="one_to_one",
    )
    if not merged["cell_id_selector"].eq(merged["cell_id_outcome"]).all():
        raise RuntimeError(f"cell alignment changed: {unit}")
    if not merged["donor_id_selector"].eq(merged["donor_id_outcome"]).all():
        raise RuntimeError(f"donor alignment changed: {unit}")
    return merged.sort_values("query_row").reset_index(drop=True)


def group_label_profiles(cells: pd.DataFrame) -> pd.DataFrame:
    counts = (
        cells.groupby(["group_id", "author_label"], observed=True)
        .size()
        .rename("label_cells")
        .reset_index()
    )
    totals = counts.groupby("group_id")["label_cells"].sum().rename("group_cells")
    counts = counts.merge(totals, on="group_id", validate="many_to_one")
    counts["label_fraction"] = counts["label_cells"] / counts["group_cells"]
    return counts


def read_actions(unit: str, method: str) -> pd.DataFrame:
    actions = pd.read_csv(
        PLAN_ROOT / unit / "plans" / f"{method}.actions.tsv.gz", sep="\t"
    )
    actions["group_id"] = actions["group_ids"].map(lambda value: json.loads(value)[0])
    if not actions["group_count"].eq(1).all():
        raise RuntimeError(f"non-singleton action in {unit}/{method}")
    return actions


def first_resolution_table(eligibility: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for unit in UNITS:
        cells = selected_outcomes(unit)
        profiles = group_label_profiles(cells)
        rare_labels = eligibility.loc[
            eligibility["unit_id"].eq(unit) & eligibility["primary_rare"], "label"
        ].tolist()
        for method in METHODS:
            actions = read_actions(unit, method)
            action_count = len(actions)
            ranked = actions[["action_rank", "group_id"]].merge(
                profiles, on="group_id", how="left", validate="one_to_many"
            )
            for label in rare_labels:
                qualifying = ranked.loc[
                    ranked["author_label"].eq(label)
                    & ranked["label_cells"].ge(5)
                    & ranked["label_fraction"].ge(0.50)
                ].sort_values("action_rank")
                if qualifying.empty:
                    rows.append(
                        {
                            "unit_id": unit,
                            "label": label,
                            "method_id": method,
                            "action_count": action_count,
                            "resolved": False,
                            "first_action_rank": action_count,
                            "normalized_first_resolution_fraction": 1.0,
                            "first_group_id": "",
                            "first_group_label_cells": 0,
                            "first_group_cells": 0,
                            "first_group_label_fraction": 0.0,
                        }
                    )
                    continue
                first = qualifying.iloc[0]
                rows.append(
                    {
                        "unit_id": unit,
                        "label": label,
                        "method_id": method,
                        "action_count": action_count,
                        "resolved": True,
                        "first_action_rank": int(first["action_rank"]),
                        "normalized_first_resolution_fraction": float(
                            first["action_rank"] / action_count
                        ),
                        "first_group_id": first["group_id"],
                        "first_group_label_cells": int(first["label_cells"]),
                        "first_group_cells": int(first["group_cells"]),
                        "first_group_label_fraction": float(first["label_fraction"]),
                    }
                )
    return pd.DataFrame(rows)


def select_cases(first: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    pivot = first.pivot(
        index=["unit_id", "label"],
        columns="method_id",
        values="normalized_first_resolution_fraction",
    ).reset_index()
    pivot["rank_advantage_Facility_minus_scRIVE"] = (
        pivot["FacilityLocation"] - pivot["scRIVE"]
    )
    summary = (
        pivot.groupby("label", observed=True)
        .agg(
            eligible_folds=("unit_id", "size"),
            mean_rank_advantage=("rank_advantage_Facility_minus_scRIVE", "mean"),
            median_rank_advantage=("rank_advantage_Facility_minus_scRIVE", "median"),
            positive_advantage_folds=(
                "rank_advantage_Facility_minus_scRIVE",
                lambda values: int(np.sum(np.asarray(values) > 0)),
            ),
            mean_scRIVE_first_fraction=("scRIVE", "mean"),
            mean_Facility_first_fraction=("FacilityLocation", "mean"),
        )
        .reset_index()
    )
    summary = summary.sort_values(
        [
            "mean_rank_advantage",
            "positive_advantage_folds",
            "eligible_folds",
            "label",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    summary["case_rank"] = np.arange(1, len(summary) + 1)
    summary["eligible_for_case"] = (
        summary["eligible_folds"].ge(2)
        & summary["mean_rank_advantage"].gt(0)
        & summary["positive_advantage_folds"].ge(2)
    )
    selected = summary.loc[summary["eligible_for_case"], "label"].head(3).tolist()
    summary["selected_case"] = summary["label"].isin(selected)
    return summary, selected


def load_heldout_matrix(unit: str) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    root = PRIVATE_ROOT / unit
    shape = tuple(read_json(root / "heldout_query_counts_shape.json")["shape"])
    matrix = sparse.csr_matrix(
        (
            np.load(root / "heldout_query_counts_data.npy"),
            np.load(root / "heldout_query_counts_indices.npy"),
            np.load(root / "heldout_query_counts_indptr.npy"),
        ),
        shape=shape,
    )
    features = pd.read_csv(root / "heldout_feature_metadata.tsv.gz", sep="\t")
    if matrix.shape != (8000, len(features)):
        raise RuntimeError(f"held-out matrix contract changed: {unit}")
    library = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(10000.0, library, out=np.zeros_like(library), where=library > 0)
    normalized = matrix.multiply(scale[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized, features


def benjamini_hochberg(values: Iterable[float]) -> np.ndarray:
    pvalues = np.asarray(tuple(values), dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return output


def feature_symbol_map(h5ad_path: Path) -> pd.DataFrame:
    atlas = ad.read_h5ad(h5ad_path, backed="r")
    try:
        frame = atlas.var[["feature_name"]].reset_index(names="feature_id")
    finally:
        atlas.file.close()
    return frame


def expression_analysis(
    case_labels: list[str], h5ad_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbol_map = feature_symbol_map(h5ad_path)
    unit_effect_frames: list[pd.DataFrame] = []
    unit_inventory_rows: list[dict[str, object]] = []
    by_case: dict[str, list[dict[str, object]]] = {label: [] for label in case_labels}

    for unit in UNITS:
        cells = selected_outcomes(unit)
        matrix, features = load_heldout_matrix(unit)
        features = features.merge(symbol_map, on="feature_id", how="left", validate="one_to_one")
        if features["feature_name"].isna().any():
            raise RuntimeError(f"missing feature symbols: {unit}")
        labels = cells["author_label"].to_numpy()
        donors = cells["donor_id_outcome"].to_numpy()
        for case_label in case_labels:
            for donor in sorted(set(map(str, donors))):
                donor_mask = donors == donor
                case_mask = donor_mask & (labels == case_label)
                comparator_mask = donor_mask & (labels != case_label)
                n_case = int(case_mask.sum())
                n_comparator = int(comparator_mask.sum())
                eligible = n_case >= 5 and n_comparator >= 50
                unit_inventory_rows.append(
                    {
                        "case_label": case_label,
                        "unit_id": unit,
                        "donor_id": donor,
                        "case_cells": n_case,
                        "comparator_cells": n_comparator,
                        "eligible_expression_unit": eligible,
                    }
                )
                if not eligible:
                    continue
                case_matrix = matrix[case_mask]
                comparator_matrix = matrix[comparator_mask]
                case_mean = np.asarray(case_matrix.mean(axis=0)).ravel()
                comparator_mean = np.asarray(comparator_matrix.mean(axis=0)).ravel()
                case_detection = np.asarray(case_matrix.getnnz(axis=0), dtype=float) / n_case
                comparator_detection = (
                    np.asarray(comparator_matrix.getnnz(axis=0), dtype=float) / n_comparator
                )
                effect = case_mean - comparator_mean
                unit_record = {
                    "unit_id": unit,
                    "donor_id": donor,
                    "case_cells": n_case,
                    "comparator_cells": n_comparator,
                    "effect": effect,
                    "case_detection": case_detection,
                    "comparator_detection": comparator_detection,
                    "features": features,
                }
                by_case[case_label].append(unit_record)
                unit_effect_frames.append(
                    pd.DataFrame(
                        {
                            "case_label": case_label,
                            "unit_id": unit,
                            "donor_id": donor,
                            "case_cells": n_case,
                            "comparator_cells": n_comparator,
                            "heldout_feature_index": features["heldout_feature_index"],
                            "feature_id": features["feature_id"],
                            "feature_name": features["feature_name"],
                            "within_donor_log1p_effect": effect,
                            "case_detection_fraction": case_detection,
                            "comparator_detection_fraction": comparator_detection,
                        }
                    )
                )

    statistics_frames: list[pd.DataFrame] = []
    for case_label, records in by_case.items():
        if not records:
            continue
        features = records[0]["features"]
        effects = np.stack([record["effect"] for record in records])
        case_detection = np.stack([record["case_detection"] for record in records])
        comparator_detection = np.stack(
            [record["comparator_detection"] for record in records]
        )
        pvalues = np.ones(effects.shape[1], dtype=float)
        for index in range(effects.shape[1]):
            values = effects[:, index]
            if np.allclose(values, 0.0):
                continue
            try:
                pvalues[index] = float(
                    stats.wilcoxon(
                        values,
                        alternative="two-sided",
                        zero_method="wilcox",
                        method="auto",
                    ).pvalue
                )
            except ValueError:
                pvalues[index] = 1.0
        frame = pd.DataFrame(
            {
                "case_label": case_label,
                "independent_donor_fold_units": len(records),
                "heldout_feature_index": features["heldout_feature_index"],
                "feature_id": features["feature_id"],
                "feature_name": features["feature_name"],
                "median_within_donor_log1p_effect": np.median(effects, axis=0),
                "mean_case_detection_fraction": case_detection.mean(axis=0),
                "mean_comparator_detection_fraction": comparator_detection.mean(axis=0),
                "detection_fraction_difference": (
                    case_detection.mean(axis=0) - comparator_detection.mean(axis=0)
                ),
                "wilcoxon_two_sided_p": pvalues,
                "benjamini_hochberg_q": benjamini_hochberg(pvalues),
            }
        )
        frame["qualifying_gene"] = (
            frame["benjamini_hochberg_q"].lt(0.05)
            & frame["median_within_donor_log1p_effect"].gt(0)
            & frame["mean_case_detection_fraction"].ge(0.10)
        )
        frame = frame.sort_values(
            [
                "qualifying_gene",
                "median_within_donor_log1p_effect",
                "detection_fraction_difference",
                "feature_name",
                "feature_id",
            ],
            ascending=[False, False, False, True, True],
        ).reset_index(drop=True)
        frame["gene_rank_within_case"] = np.arange(1, len(frame) + 1)
        statistics_frames.append(frame)

    effects_frame = pd.concat(unit_effect_frames, ignore_index=True)
    statistics_frame = pd.concat(statistics_frames, ignore_index=True)
    inventory_frame = pd.DataFrame(unit_inventory_rows)
    return effects_frame, statistics_frame, inventory_frame


def case_group_records(first: pd.DataFrame, case_labels: list[str]) -> pd.DataFrame:
    selected = first.loc[
        first["label"].isin(case_labels)
        & first["method_id"].isin(["scRIVE", "FacilityLocation"])
        & first["resolved"]
    ].copy()
    frames: list[pd.DataFrame] = []
    for unit in UNITS:
        evidence = pd.read_csv(PLAN_ROOT / unit / "group_evidence.tsv.gz", sep="\t")
        current = selected.loc[selected["unit_id"].eq(unit)].merge(
            evidence,
            left_on="first_group_id",
            right_on="group_id",
            how="left",
            validate="many_to_one",
        )
        frames.append(current)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise SystemExit("P47 output exists; refusing to overwrite")
    started = time.perf_counter()
    verified = verify_inputs()
    eligibility = pd.read_csv(EVALUATION_ROOT / "label_eligibility.tsv.gz", sep="\t")
    first = first_resolution_table(eligibility)
    label_summary, cases = select_cases(first)
    if cases:
        effects, expression_stats, expression_inventory = expression_analysis(
            cases, Path(verified["h5ad_path"])
        )
        top_genes = (
            expression_stats.loc[expression_stats["qualifying_gene"]]
            .groupby("case_label", observed=True, group_keys=False)
            .head(5)
            .reset_index(drop=True)
        )
        group_records = case_group_records(first, cases)
    else:
        effects = pd.DataFrame()
        expression_stats = pd.DataFrame()
        expression_inventory = pd.DataFrame()
        top_genes = pd.DataFrame()
        group_records = pd.DataFrame()

    case_decisions: list[dict[str, object]] = []
    for case_label in cases:
        eligible_units = int(
            expression_inventory.loc[
                expression_inventory["case_label"].eq(case_label)
                & expression_inventory["eligible_expression_unit"]
            ].shape[0]
        )
        qualifying_genes = int(
            expression_stats.loc[
                expression_stats["case_label"].eq(case_label)
                & expression_stats["qualifying_gene"]
            ].shape[0]
        )
        case_decisions.append(
            {
                "case_label": case_label,
                "eligible_donor_fold_units": eligible_units,
                "qualifying_heldout_genes": qualifying_genes,
                "passes_expression_case_gate": eligible_units >= 3
                and qualifying_genes >= 3,
            }
        )
    main_eligible_cases = sum(
        bool(record["passes_expression_case_gate"]) for record in case_decisions
    )
    decision = (
        "GO_P47_C19_EXPLORATORY_CASE_FIGURE"
        if len(cases) >= 2 and main_eligible_cases >= 2
        else "STOP_P47_MAIN_CASE_FIGURE_SUPPLEMENT_ONLY"
    )

    STAGE.mkdir(parents=True, exist_ok=False)
    write_frame(STAGE / "first_resolution_by_fold_label_method.tsv.gz", first)
    write_frame(STAGE / "rare_label_case_ranking.tsv.gz", label_summary)
    if cases:
        write_frame(STAGE / "expression_donor_effects.tsv.gz", effects)
        write_frame(STAGE / "expression_gene_statistics.tsv.gz", expression_stats)
        write_frame(STAGE / "expression_unit_inventory.tsv.gz", expression_inventory)
        if not top_genes.empty:
            write_frame(STAGE / "top_case_genes.tsv.gz", top_genes)
        if not group_records.empty:
            write_frame(STAGE / "case_first_group_evidence.tsv.gz", group_records)
    case_decision_frame = pd.DataFrame(case_decisions)
    if not case_decision_frame.empty:
        write_frame(STAGE / "case_decision.tsv.gz", case_decision_frame)

    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "public_method_name": "scRIVE",
        "evidence_type": "post_release_exploratory_empirical_analysis",
        "candidate_case_labels": cases,
        "candidate_case_count": len(cases),
        "main_eligible_case_count": main_eligible_cases,
        "fold_label_method_records": len(first),
        "primary_rare_label_fold_units": int(
            first[["unit_id", "label"]].drop_duplicates().shape[0]
        ),
        "expression_donor_effect_records": len(effects),
        "qualifying_gene_records": int(
            expression_stats["qualifying_gene"].sum()
        )
        if not expression_stats.empty
        else 0,
        "input_verification": {
            "plan_manifest_sha256": verified["plan_manifest_sha256"],
            "private_manifest_sha256": verified["private_manifest_sha256"],
            "h5ad_sha256": verified["h5ad_sha256"],
        },
        "protocol_sha256": sha256(PROTOCOL),
        "selection_rule_changed_after_results": False,
        "manual_marker_selection_used": False,
        "cell_level_p_values_used": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(STAGE / "receipt.json", receipt)
    receipt["artifact_hashes"] = {
        path.relative_to(STAGE).as_posix(): sha256(path)
        for path in sorted(STAGE.rglob("*"))
        if path.is_file() and path.name != "receipt.json"
    }
    write_json(STAGE / "receipt.json", receipt)
    STAGE.replace(OUTPUT)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

