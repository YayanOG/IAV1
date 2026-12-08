"""Bjontegaard Delta Rate (BD-Rate) and BD-Quality via cubic PCHIP interpolation."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator


def _prepare_rd_curve(
    rates: Sequence[float],
    qualities: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    if len(rates) != len(qualities):
        raise ValueError("rates and qualities must have the same length.")
    if len(rates) < 3:
        raise ValueError("At least 3 RD points are required for cubic PCHIP BD-Rate.")

    r = np.asarray(rates, dtype=np.float64)
    q = np.asarray(qualities, dtype=np.float64)
    if np.any(r <= 0.0):
        raise ValueError("All bitrates must be strictly positive.")

    # Sort by ascending quality
    order = np.argsort(q)
    q_sorted = q[order]
    log_r_sorted = np.log(r[order])

    # Deduplicate any identical quality samples by averaging log-rates
    uniq_q, inv = np.unique(q_sorted, return_inverse=True)
    if len(uniq_q) < 3:
        raise ValueError("At least 3 distinct quality values are required for PCHIP interpolation.")
    if len(uniq_q) < len(q_sorted):
        avg_log_r = np.zeros_like(uniq_q)
        for i in range(len(uniq_q)):
            avg_log_r[i] = float(np.mean(log_r_sorted[inv == i]))
        return uniq_q, avg_log_r

    return q_sorted, log_r_sorted


def compute_bd_rate(
    anchor_rates: Sequence[float],
    anchor_qualities: Sequence[float],
    test_rates: Sequence[float],
    test_qualities: Sequence[float],
) -> float:
    """Compute Bjontegaard Delta Rate (%) using monotone cubic PCHIP interpolation.

    Negative values mean ``test`` achieves the same perceptual quality at a
    **lower bitrate** than ``anchor`` (e.g., ``-8.5`` means 8.5% bitrate savings).
    """
    q_anchor, lr_anchor = _prepare_rd_curve(anchor_rates, anchor_qualities)
    q_test, lr_test = _prepare_rd_curve(test_rates, test_qualities)

    q_min = max(float(q_anchor[0]), float(q_test[0]))
    q_max = min(float(q_anchor[-1]), float(q_test[-1]))
    if q_max <= q_min:
        raise ValueError(
            f"No overlapping quality interval between anchor [{q_anchor[0]:.3f}, {q_anchor[-1]:.3f}] "
            f"and test [{q_test[0]:.3f}, {q_test[-1]:.3f}]."
        )

    pchip_anchor = PchipInterpolator(q_anchor, lr_anchor)
    pchip_test = PchipInterpolator(q_test, lr_test)

    int_anchor = float(pchip_anchor.integrate(q_min, q_max))
    int_test = float(pchip_test.integrate(q_min, q_max))

    avg_diff = (int_test - int_anchor) / (q_max - q_min)
    return float((np.exp(avg_diff) - 1.0) * 100.0)


def compute_bd_quality(
    anchor_rates: Sequence[float],
    anchor_qualities: Sequence[float],
    test_rates: Sequence[float],
    test_qualities: Sequence[float],
) -> float:
    """Compute Bjontegaard Delta Quality (positive = higher quality at equal bitrate)."""
    if len(anchor_rates) < 3 or len(test_rates) < 3:
        raise ValueError("At least 3 RD points are required for BD-Quality.")

    lr_a = np.log(np.asarray(anchor_rates, dtype=np.float64))
    q_a = np.asarray(anchor_qualities, dtype=np.float64)
    order_a = np.argsort(lr_a)
    lr_a, q_a = lr_a[order_a], q_a[order_a]

    lr_t = np.log(np.asarray(test_rates, dtype=np.float64))
    q_t = np.asarray(test_qualities, dtype=np.float64)
    order_t = np.argsort(lr_t)
    lr_t, q_t = lr_t[order_t], q_t[order_t]

    r_min = max(float(lr_a[0]), float(lr_t[0]))
    r_max = min(float(lr_a[-1]), float(lr_t[-1]))
    if r_max <= r_min:
        raise ValueError("No overlapping bitrate range between anchor and test.")

    p_a = PchipInterpolator(lr_a, q_a)
    p_t = PchipInterpolator(lr_t, q_t)
    return float((float(p_t.integrate(r_min, r_max)) - float(p_a.integrate(r_min, r_max))) / (r_max - r_min))
