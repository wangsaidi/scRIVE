"""Inference helpers that never duplicate a donor or review action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ContrastInference:
    full_sample_estimate: float
    jackknife_bias_corrected_estimate: float
    standard_error: float
    confidence_interval_low: float
    confidence_interval_high: float
    degrees_of_freedom: int
    t_p_value_two_sided: float
    sign_flip_p_value_two_sided: float
    sign_flip_p_value_greater: float
    pseudo_observation_count: int


def pseudo_observations(
    full_estimate: float,
    leave_one_estimates: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return delete-one-cluster pseudo-observations for one stratum."""

    values = np.asarray(leave_one_estimates, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or np.any(~np.isfinite(values)):
        raise ValueError("leave-one estimates must be a finite vector of length >= 3")
    n = len(values)
    return n * float(full_estimate) - (n - 1) * values


def _sign_flip_p_values(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
    chunk_size: int = 20000,
) -> tuple[float, float]:
    if replicates < 9999:
        raise ValueError("at least 9,999 sign-flip replicates are required")
    observed = float(np.mean(values))
    observed_absolute = abs(observed)
    rng = np.random.default_rng(int(seed))
    two_sided_exceedances = 0
    greater_exceedances = 0
    completed = 0
    while completed < int(replicates):
        current = min(int(chunk_size), int(replicates) - completed)
        signs = rng.integers(0, 2, size=(current, len(values)), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = (signs @ values) / len(values)
        two_sided_exceedances += int(
            np.count_nonzero(np.abs(permuted) >= observed_absolute - 1e-15)
        )
        greater_exceedances += int(
            np.count_nonzero(permuted >= observed - 1e-15)
        )
        completed += current
    denominator = int(replicates) + 1
    return (
        (two_sided_exceedances + 1) / denominator,
        (greater_exceedances + 1) / denominator,
    )


def summarize_pseudo_observations(
    full_sample_estimate: float,
    pseudo_values: Sequence[float] | np.ndarray,
    *,
    confidence_level: float,
    sign_flip_replicates: int,
    sign_flip_seed: int,
) -> ContrastInference:
    """Summarize cluster-jackknife pseudo-observations with two null tests."""

    values = np.asarray(pseudo_values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or np.any(~np.isfinite(values)):
        raise ValueError("pseudo-observations must be a finite vector of length >= 3")
    if not 0.0 < float(confidence_level) < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    count = len(values)
    degrees = count - 1
    estimate = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(count))
    alpha = 1.0 - float(confidence_level)
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees))
    if standard_error == 0.0:
        t_p = 0.0 if estimate != 0.0 else 1.0
    else:
        statistic = estimate / standard_error
        t_p = float(2.0 * stats.t.sf(abs(statistic), degrees))
    flip_two, flip_greater = _sign_flip_p_values(
        values,
        replicates=int(sign_flip_replicates),
        seed=int(sign_flip_seed),
    )
    return ContrastInference(
        full_sample_estimate=float(full_sample_estimate),
        jackknife_bias_corrected_estimate=estimate,
        standard_error=standard_error,
        confidence_interval_low=estimate - critical * standard_error,
        confidence_interval_high=estimate + critical * standard_error,
        degrees_of_freedom=degrees,
        t_p_value_two_sided=t_p,
        sign_flip_p_value_two_sided=float(flip_two),
        sign_flip_p_value_greater=float(flip_greater),
        pseudo_observation_count=count,
    )


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return Holm family-wise-error adjusted P values."""

    ordered = sorted(
        ((str(key), float(value)) for key, value in p_values.items()),
        key=lambda item: (item[1], item[0]),
    )
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid P value for {key}: {value}")
        running = max(running, (count - rank) * value)
        adjusted[key] = min(1.0, running)
    return adjusted
