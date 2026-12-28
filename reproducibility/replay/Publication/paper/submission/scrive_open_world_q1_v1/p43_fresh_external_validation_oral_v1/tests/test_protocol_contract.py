from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
Q1 = ROOT.parent


def test_registry_and_method_lock_are_exactly_aligned() -> None:
    registry = json.loads(
        (ROOT / "config" / "dataset_evaluation_registry_v1.json").read_text()
    )
    method_lock = Q1 / "p42_uniform_donor_robust_queue_v1" / "locks" / "scrive_method_lock_v1.json"
    assert hashlib.sha256(method_lock.read_bytes()).hexdigest() == registry["method_lock"]["sha256"]
    assert registry["public_method_name"] == "scRIVE"
    dataset = registry["datasets"]["C19"]
    assert dataset["expected_cells"] == 87000
    assert dataset["registered_donors"] == 28
    assert dataset["registered_canonical_cell_types"] == 22
    assert dataset["expected_bytes"] == 542015789
    assert dataset["raw_count_location"] == "raw.X"
    assert dataset["outer_folds"] == 4


def test_confirmatory_gate_and_firewall_are_not_relaxed() -> None:
    registry = json.loads(
        (ROOT / "config" / "dataset_evaluation_registry_v1.json").read_text()
    )
    evaluation = registry["evaluation"]
    firewall = registry["firewall"]
    assert evaluation["primary_comparator"] == "FacilityLocation"
    assert evaluation["bootstrap_replicates"] == 10000
    assert evaluation["rare_superiority_lower_bound"] == 0.0
    assert evaluation["common_noninferiority_margin"] == -0.02
    assert firewall["release_requires_structural_go"] is True
    assert firewall["all_four_label_free_folds_complete_before_any_outcome_release"] is True
    assert firewall["replacement_dataset_after_access_permitted"] is False
    assert firewall["prior_dataset_reuse_permitted"] is False
