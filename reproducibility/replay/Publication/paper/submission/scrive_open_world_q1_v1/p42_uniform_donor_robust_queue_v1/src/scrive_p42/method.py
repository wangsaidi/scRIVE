"""Locked public scRIVE method entry point."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from scrive_p41 import DonorRobustPlan, build_donor_robust_facility_order


NEIGHBOR_COUNT = 32
RARITY_EXPONENT = 0.0
GLOBAL_CLASS_WEIGHT = 0.30
DONOR_CLASS_WEIGHT = 0.20
FACILITY_WEIGHT = 0.50


def build_scrive_order(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_sizes: Sequence[int | float] | np.ndarray,
    group_ids: Sequence[str],
    donor_ids: Sequence[str],
) -> DonorRobustPlan:
    """Build the fixed scRIVE singleton review queue."""

    return build_donor_robust_facility_order(
        probabilities,
        group_sizes,
        group_ids,
        donor_ids,
        neighbor_count=NEIGHBOR_COUNT,
        rarity_exponent=RARITY_EXPONENT,
        global_class_weight=GLOBAL_CLASS_WEIGHT,
        donor_class_weight=DONOR_CLASS_WEIGHT,
    )
