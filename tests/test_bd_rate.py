"""Unit tests for PCHIP cubic Bjontegaard Delta Rate (BD-Rate) mathematics."""

from __future__ import annotations

import pytest

from benchmarks.bd_rate import compute_bd_quality, compute_bd_rate


def test_bd_rate_identical_curves_is_zero() -> None:
    rates = [500.0, 1000.0, 2000.0, 4000.0]
    quals = [75.0, 84.0, 91.0, 95.5]
    bd = compute_bd_rate(rates, quals, rates, quals)
    assert abs(bd) < 1e-9


def test_bd_rate_exact_constant_bitrate_savings() -> None:
    anchor_rates = [600.0, 1200.0, 2400.0, 4800.0]
    quals = [74.0, 83.5, 90.2, 95.0]
    # 10% lower bitrate at identical quality -> BD-Rate must equal -10.0%
    test_rates_better = [r * 0.90 for r in anchor_rates]
    bd_better = compute_bd_rate(anchor_rates, quals, test_rates_better, quals)
    assert abs(bd_better - (-10.0)) < 0.05

    # 20% higher bitrate at identical quality -> BD-Rate must equal +20.0%
    test_rates_worse = [r * 1.20 for r in anchor_rates]
    bd_worse = compute_bd_rate(anchor_rates, quals, test_rates_worse, quals)
    assert abs(bd_worse - 20.0) < 0.05


def test_bd_rate_order_invariance_and_bd_quality() -> None:
    anchor_rates = [4000.0, 1000.0, 2000.0, 500.0]
    anchor_quals = [95.0, 84.0, 91.0, 74.0]
    test_rates = [450.0, 900.0, 1800.0, 3600.0]
    test_quals = [74.0, 84.0, 91.0, 95.0]

    bd = compute_bd_rate(anchor_rates, anchor_quals, test_rates, test_quals)
    assert abs(bd - (-10.0)) < 0.05

    # Higher quality at equal bitrates -> positive BD-Quality
    bd_q = compute_bd_quality(
        [500.0, 1000.0, 2000.0, 4000.0],
        [74.0, 84.0, 91.0, 95.0],
        [500.0, 1000.0, 2000.0, 4000.0],
        [76.0, 86.0, 93.0, 97.0],
    )
    assert abs(bd_q - 2.0) < 0.05


def test_bd_rate_validation_errors() -> None:
    with pytest.raises(ValueError):
        compute_bd_rate([500.0, 1000.0], [80.0, 90.0], [500.0, 1000.0], [80.0, 90.0])

    # Non-overlapping quality intervals
    with pytest.raises(ValueError):
        compute_bd_rate(
            [500.0, 1000.0, 2000.0],
            [60.0, 65.0, 70.0],
            [500.0, 1000.0, 2000.0],
            [85.0, 90.0, 95.0],
        )
