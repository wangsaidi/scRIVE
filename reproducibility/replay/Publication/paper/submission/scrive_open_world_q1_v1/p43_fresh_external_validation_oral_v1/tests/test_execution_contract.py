from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q1_ROOT = ROOT.parent


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_selector_module() -> object:
    path = ROOT / "scripts" / "run_c19_label_free_selector_v1.py"
    spec = importlib.util.spec_from_file_location("p43_selector_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_registry_alignment() -> None:
    dataset = read_json(ROOT / "config" / "dataset_evaluation_registry_v1.json")
    execution = read_json(ROOT / "config" / "execution_registry_v1.json")
    selector = read_json(ROOT / "config" / "selector_execution_registry_v1.json")
    outcome = read_json(ROOT / "config" / "outcome_evaluation_registry_v1.json")
    assert dataset["cohort"]["cells_per_role"] == 8000
    assert execution["cohort_materialization"]["cells_per_role"] == 8000
    assert selector["execution_units"] == [
        "C19_F1",
        "C19_F2",
        "C19_F3",
        "C19_F4",
    ]
    random = selector["random_comparator"]
    assert random["seed_last"] - random["seed_first"] + 1 == 100
    assert random["seed_count"] == 100
    assert outcome["primary_comparator"] == "FacilityLocation"
    assert outcome["bootstrap"]["replicates"] == 10000
    assert outcome["confirmatory_gate"][
        "aggregate_rare_difference_lower_95_must_exceed"
    ] == 0.0
    assert outcome["confirmatory_gate"][
        "aggregate_common_difference_lower_95_must_exceed"
    ] == -0.02


def test_locked_method_parameters_match_registry() -> None:
    lock = read_json(
        Q1_ROOT
        / "p42_uniform_donor_robust_queue_v1"
        / "locks"
        / "scrive_method_lock_v1.json"
    )
    assert lock["decision"] == (
        "SCRIVE_METHOD_PARAMETERIZATION_FROZEN_BEFORE_FRESH_EXTERNAL_DATASET_SELECTION"
    )
    assert lock["selected_parameterization"] == {
        "donor_class_weight": 0.2,
        "facility_weight": 0.5,
        "global_class_weight": 0.3,
        "neighbor_count": 32,
        "rarity_exponent": 0.0,
    }


def test_selector_builds_complete_input_invariant_singleton_queues() -> None:
    module = load_selector_module()
    ReviewGroup = module.ReviewGroup
    groups = tuple(
        ReviewGroup(
            group_id=f"G{index:02d}",
            donor_id=f"D{index % 3}",
            ontology_anchor="CL:0000000",
            proposed_node="CL:0000000",
            representation=tuple(
                np.sqrt(np.eye(3, dtype=float)[index % 3] * 0.8 + 0.2 / 3)
            ),
            group_size=10 + index,
            quality_score=0.9,
            stability_score=0.8,
            review_priority=1.0 / (index + 1),
        )
        for index in range(9)
    )
    config = read_json(ROOT / "config" / "selector_execution_registry_v1.json")
    _, certificate, replay, plans = module.build_comparator_plans(
        groups, [group.group_id for group in groups], config
    )
    assert len(plans) == 106
    assert certificate["all_groups_emitted_once"]
    assert certificate["objective_monotone"]
    assert certificate["greedy_marginals_nonincreasing"]
    assert replay["sequence_identical"]
    for _, _, plan in plans:
        emitted = [action.group_ids[0] for action in plan.actions]
        assert len(emitted) == len(set(emitted)) == len(groups)
        assert set(emitted) == {group.group_id for group in groups}
        assert all(action.action_type == "singleton" for action in plan.actions)


def test_selector_source_does_not_name_or_import_outcome_store() -> None:
    source = (ROOT / "scripts" / "run_c19_label_free_selector_v1.py").read_text(
        encoding="utf-8"
    )
    assert "private_outcomes" not in source
    assert "outcome_evaluation" not in source
    assert "scrive.evaluation" not in source
