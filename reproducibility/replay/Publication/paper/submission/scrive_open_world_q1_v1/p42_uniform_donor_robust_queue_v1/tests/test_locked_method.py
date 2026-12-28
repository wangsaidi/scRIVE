from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P41 = ROOT.parent / "p41_donor_robust_submodular_queue_v1"
sys.path[:0] = [str(ROOT / "src"), str(P41 / "src")]

from scrive_p41 import build_donor_robust_facility_order  # noqa: E402
from scrive_p42 import (  # noqa: E402
    DONOR_CLASS_WEIGHT,
    FACILITY_WEIGHT,
    GLOBAL_CLASS_WEIGHT,
    NEIGHBOR_COUNT,
    RARITY_EXPONENT,
    build_scrive_order,
)


def test_locked_constants_match_registry_and_development_winner() -> None:
    registry = json.loads(
        (ROOT / "config" / "locked_method_registry_v1.json").read_text()
    )
    winner = json.loads(
        (
            ROOT
            / "artifacts"
            / "final_c04_development_search_v1"
            / "winning_parameterization.json"
        ).read_text()
    )
    objective = registry["objective"]
    assert objective["facility_coverage_weight"] == FACILITY_WEIGHT == 0.50
    assert objective["uniform_global_class_coverage_weight"] == GLOBAL_CLASS_WEIGHT == 0.30
    assert objective["uniform_donor_class_coverage_weight"] == DONOR_CLASS_WEIGHT == 0.20
    assert objective["rarity_exponent"] == RARITY_EXPONENT == 0.0
    assert objective["facility_neighbor_count"] == NEIGHBOR_COUNT == 32
    assert winner["global_class_weight"] == GLOBAL_CLASS_WEIGHT
    assert winner["donor_class_weight"] == DONOR_CLASS_WEIGHT
    assert winner["rarity_exponent"] == RARITY_EXPONENT
    assert np.isclose(winner["facility_weight"], FACILITY_WEIGHT)


def test_public_wrapper_is_exactly_the_locked_core_parameterization() -> None:
    probabilities = np.asarray(
        [[0.8, 0.2], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9]], dtype=float
    )
    sizes = [20, 10, 8, 4]
    ids = ["a", "b", "c", "d"]
    donors = ["x", "x", "y", "z"]
    public = build_scrive_order(probabilities, sizes, ids, donors)
    core = build_donor_robust_facility_order(
        probabilities,
        sizes,
        ids,
        donors,
        neighbor_count=32,
        rarity_exponent=0.0,
        global_class_weight=0.30,
        donor_class_weight=0.20,
    )
    assert public.certificate.ordered_group_ids == core.certificate.ordered_group_ids
    assert public.certificate.input_sha256 == core.certificate.input_sha256
    assert public.certificate.sequence_sha256 == core.certificate.sequence_sha256
