"""Audit every frozen C19 queue before authorizing sealed outcome release."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN_ROOT = ROOT / "data" / "selector_plans_v1"
SELECTOR_RECEIPT = (
    ROOT / "artifacts" / "label_free_selector_execution_v1" / "receipt.json"
)
FIREWALL_AUDIT = ROOT / "artifacts" / "firewall_audit_v1" / "receipt.json"
EXECUTION_LOCK = ROOT / "locks" / "execution_pipeline_lock_v1.json"
SELECTOR_CONFIG = ROOT / "config" / "selector_execution_registry_v1.json"
OUTPUT = ROOT / "artifacts" / "label_free_structural_audit_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_tsv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def verify_lock() -> None:
    lock = read_json(EXECUTION_LOCK)
    if lock.get("decision") != (
        "P43_EXECUTION_PIPELINE_FROZEN_BEFORE_EXPRESSION_OR_LABEL_VALUE_ACCESS"
    ):
        raise RuntimeError("P43 execution pipeline lock changed")
    for relative, expected in lock["locked_file_hashes"].items():
        path = (ROOT / str(relative)).resolve()
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"execution-locked file changed: {relative}")


def expected_plan_ids(config: dict[str, Any]) -> set[str]:
    random = config["random_comparator"]
    seeds = range(int(random["seed_first"]), int(random["seed_last"]) + 1)
    return {
        "scRIVE",
        *map(str, config["deterministic_comparators"]),
        *(f"RandomSingleton__seed_{seed}" for seed in seeds),
    }


def audit_unit(unit_id: str, expected: set[str]) -> dict[str, object]:
    root = PLAN_ROOT / unit_id
    manifest_path = root / "unit_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "PASS_LABEL_FREE_UNIT_READY_FOR_STRUCTURAL_AUDIT":
        raise RuntimeError(f"selector unit did not pass: {unit_id}")
    for relative, digest in manifest["files"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"selector output changed: {unit_id}/{relative}")
    summaries = {str(row["plan_id"]): row for row in manifest["plans"]}
    if set(summaries) != expected or len(summaries) != len(manifest["plans"]):
        raise RuntimeError(f"plan inventory differs from registry: {unit_id}")
    group_rows = read_tsv_gz(root / "group_evidence.tsv.gz")
    groups = {row["group_id"]: row for row in group_rows}
    if len(groups) != int(manifest["group_count"]):
        raise RuntimeError(f"group inventory is invalid: {unit_id}")
    plan_rows: list[dict[str, object]] = []
    for plan_id, summary in sorted(summaries.items()):
        action_path = root / str(summary["actions_relative_path"])
        if sha256(action_path) != summary["actions_sha256"]:
            raise RuntimeError(f"action hash changed: {unit_id}/{plan_id}")
        actions = read_tsv_gz(action_path)
        ranks = [int(row["action_rank"]) for row in actions]
        emitted: list[str] = []
        singleton = True
        donor_match = True
        for row in actions:
            group_ids = tuple(json.loads(row["group_ids"]))
            donor_ids = tuple(json.loads(row["donor_ids"]))
            emitted.extend(map(str, group_ids))
            singleton &= (
                row["action_type"] == "singleton"
                and int(row["group_count"]) == 1
                and len(group_ids) == 1
                and len(donor_ids) == 1
            )
            donor_match &= bool(group_ids) and bool(donor_ids) and (
                groups[str(group_ids[0])]["donor_id"] == str(donor_ids[0])
            )
        checks = {
            "singleton_only": singleton,
            "action_ranks_contiguous": ranks == list(range(1, len(actions) + 1)),
            "complete_group_coverage": set(emitted) == set(groups),
            "no_duplicate_group": len(emitted) == len(set(emitted)) == len(groups),
            "donor_ids_match_groups": donor_match,
        }
        if not all(checks.values()):
            raise RuntimeError(f"structural plan failure: {unit_id}/{plan_id}: {checks}")
        plan_rows.append(
            {
                "unit_id": unit_id,
                "plan_id": plan_id,
                "action_count": len(actions),
                **checks,
            }
        )
    certificate_path = root / str(manifest["scRIVE_certificate_relative_path"])
    replay_path = root / str(manifest["scRIVE_reverse_replay_relative_path"])
    if (
        sha256(certificate_path) != manifest["scRIVE_certificate_sha256"]
        or sha256(replay_path) != manifest["scRIVE_reverse_replay_sha256"]
    ):
        raise RuntimeError(f"scRIVE certificate hash changed: {unit_id}")
    certificate = read_json(certificate_path)
    replay = read_json(replay_path)
    certificate_checks = {
        "all_groups_emitted_once": bool(certificate["all_groups_emitted_once"]),
        "objective_monotone": bool(certificate["objective_monotone"]),
        "greedy_marginals_nonincreasing": bool(
            certificate["greedy_marginals_nonincreasing"]
        ),
        "sequence_identical_under_reverse_input": bool(replay["sequence_identical"]),
        "sequence_hash_identical_under_reverse_input": bool(
            replay["sequence_sha256_identical"]
        ),
        "input_hash_identical_under_reverse_input": bool(
            replay["canonical_input_sha256_identical"]
        ),
    }
    if not all(certificate_checks.values()):
        raise RuntimeError(f"scRIVE certificate failed: {unit_id}")
    return {
        "unit_id": unit_id,
        "group_count": len(groups),
        "plan_count": len(summaries),
        "all_plans_singleton_complete": True,
        "scRIVE_certificate_pass": True,
        "unit_manifest_sha256": sha256(manifest_path),
        "plan_rows": plan_rows,
    }


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit("structural audit output exists; refusing to overwrite")
    verify_lock()
    selector = read_json(SELECTOR_RECEIPT)
    firewall = read_json(FIREWALL_AUDIT)
    if selector.get("decision") != (
        "PASS_ALL_C19_LABEL_FREE_PLANS_READY_FOR_STRUCTURAL_AUDIT"
    ):
        raise RuntimeError("label-free selector did not pass all units")
    if firewall.get("decision") != (
        "PASS_C19_FIREWALL_AUDIT_SELECTOR_EXECUTION_AUTHORIZED"
    ):
        raise RuntimeError("firewall audit changed")
    config = read_json(SELECTOR_CONFIG)
    expected = expected_plan_ids(config)
    units = [audit_unit(str(unit_id), expected) for unit_id in config["execution_units"]]
    plan_rows = [row for unit in units for row in unit.pop("plan_rows")]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "unit_audit.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(units[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(units)
    with (OUTPUT / "plan_audit.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(plan_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(plan_rows)
    receipt = {
        "schema_version": "1.0",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "GO_C19_LABEL_FREE_STRUCTURE_SEALED_OUTCOME_RELEASE_AUTHORIZED",
        "public_method_name": "scRIVE",
        "unit_count": len(units),
        "plan_count_per_unit": len(expected),
        "all_plans_singleton_complete": True,
        "all_scRIVE_certificates_pass": True,
        "all_reverse_input_replays_pass": True,
        "query_label_values_accessed": False,
        "sealed_value_release_authorized": True,
        "selector_receipt_sha256": sha256(SELECTOR_RECEIPT),
        "firewall_audit_sha256": sha256(FIREWALL_AUDIT),
        "execution_pipeline_lock_sha256": sha256(EXECUTION_LOCK),
        "unit_audit_sha256": sha256(OUTPUT / "unit_audit.tsv"),
        "plan_audit_sha256": sha256(OUTPUT / "plan_audit.tsv"),
        "auditor_sha256": sha256(Path(__file__).resolve()),
    }
    (OUTPUT / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
