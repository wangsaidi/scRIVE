from __future__ import annotations

import numpy as np
import pytest

from scrive import (
    DONOR_CLASS_WEIGHT,
    FACILITY_WEIGHT,
    GLOBAL_CLASS_WEIGHT,
    NEIGHBOR_COUNT,
    RARITY_EXPONENT,
    build_scrive_order,
)


PROBABILITIES = np.array(
    [
        [0.12878340924508366, 0.12205868252412518, 0.3379352308083441, 0.41122267742244717],
        [0.008440324744975075, 0.46057980049437663, 0.23260582781250674, 0.29837404694814157],
        [0.021480040597377865, 0.18511850844799488, 0.183295417209809, 0.6101060337448183],
        [0.0541098241269054, 0.0021422158434638216, 0.3509751891818201, 0.5927727708478107],
        [0.0019141856652929476, 0.4244868860905064, 0.07983546765005957, 0.49376346059414106],
        [0.02549577789460722, 0.4719242406275659, 0.37535651520139307, 0.12722346627643394],
        [0.00630194891590447, 0.4261537694387743, 0.41731953052387305, 0.15022475112144823],
        [0.0905464410836408, 0.10441340084097, 0.3901204352372783, 0.41491972283811085],
        [0.005349390808135491, 0.040304150306806404, 0.34297531050299085, 0.6113711483820673],
        [0.039333692805871796, 0.6373241375105829, 0.25051501187672887, 0.07282715780681656],
        [0.037421491869000456, 0.27990036180255345, 0.11606796878306738, 0.5666101775453787],
        [0.10562683426766864, 0.5083454304009472, 0.006926108173562158, 0.37910162715782214],
    ],
    dtype=float,
)
SIZES = np.array([43, 36, 37, 8, 40, 60, 52, 26, 41, 48, 27, 58])
IDS = (
    "group-08",
    "group-04",
    "group-06",
    "group-11",
    "group-09",
    "group-02",
    "group-01",
    "group-05",
    "group-00",
    "group-07",
    "group-10",
    "group-03",
)
DONORS = (
    "donor-1",
    "donor-1",
    "donor-0",
    "donor-2",
    "donor-0",
    "donor-2",
    "donor-1",
    "donor-2",
    "donor-0",
    "donor-0",
    "donor-2",
    "donor-1",
)


def test_frozen_constants() -> None:
    assert NEIGHBOR_COUNT == 32
    assert RARITY_EXPONENT == 0.0
    assert FACILITY_WEIGHT == 0.50
    assert GLOBAL_CLASS_WEIGHT == 0.30
    assert DONOR_CLASS_WEIGHT == 0.20


def test_regression_sequence_and_hashes() -> None:
    plan = build_scrive_order(PROBABILITIES, SIZES, IDS, DONORS)
    assert plan.certificate.ordered_group_ids == (
        "group-06",
        "group-02",
        "group-03",
        "group-07",
        "group-08",
        "group-11",
        "group-01",
        "group-00",
        "group-09",
        "group-04",
        "group-05",
        "group-10",
    )
    assert plan.certificate.input_sha256 == (
        "4ffba09710cb724543b95517b01a75999265f52337123563d3b3eb90da5ac2a5"
    )
    assert plan.certificate.sequence_sha256 == (
        "4063a82168baed728cbd437e617aef57690c773a3e8ee3c1958eb184533240f6"
    )
    assert plan.certificate.all_groups_emitted_once
    assert plan.certificate.objective_monotone
    assert plan.certificate.greedy_marginals_nonincreasing


def test_input_order_invariance() -> None:
    forward = build_scrive_order(PROBABILITIES, SIZES, IDS, DONORS)
    reverse = build_scrive_order(
        PROBABILITIES[::-1], SIZES[::-1], tuple(reversed(IDS)), tuple(reversed(DONORS))
    )
    assert forward.certificate.ordered_group_ids == reverse.certificate.ordered_group_ids
    assert forward.certificate.input_sha256 == reverse.certificate.input_sha256
    assert forward.certificate.sequence_sha256 == reverse.certificate.sequence_sha256


@pytest.mark.parametrize(
    "probabilities,sizes,ids,donors,match",
    [
        (np.array([[0.0, 0.0]]), [1], ["g"], ["d"], "positive mass"),
        (np.array([[1.0], [1.0]]), [1, 1], ["g", "g"], ["d", "d"], "unique"),
        (np.array([[1.0]]), [0], ["g"], ["d"], "positive"),
        (np.array([[1.0]]), [1], ["g"], [""], "nonempty"),
    ],
)
def test_invalid_inputs_are_rejected(probabilities, sizes, ids, donors, match) -> None:
    with pytest.raises(ValueError, match=match):
        build_scrive_order(probabilities, sizes, ids, donors)

