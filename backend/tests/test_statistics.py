"""Tests for hand-verified descriptive statistics, NaN/Inf handling, and repetition grouping."""

import math

import pytest

from app.core.enums import ProvenanceTag
from app.measurement import (
    percentile,
    summarize_distribution,
    summarize_repetition_group,
    validate_finite_values,
)


def test_percentiles_and_distribution_match_hand_calculations() -> None:
    odd_values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(odd_values, 50.0) == pytest.approx(30.0)
    assert percentile(odd_values, 95.0) == pytest.approx(48.0)
    assert percentile(odd_values, 99.0) == pytest.approx(49.6)

    even_values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(even_values, 50.0) == pytest.approx(25.0)
    assert percentile(even_values, 95.0) == pytest.approx(38.5)
    assert percentile(even_values, 99.0) == pytest.approx(39.7)

    # Hand-calculated stats for [10, 20, 30, 40, 50]:
    # mean = 30.0, median = 30.0, sample variance = 1000 / 4 = 250, std = sqrt(250) = 15.811388...
    # t(0.975, df=4) = 2.776445, margin = 2.776445 * sqrt(250) / sqrt(5) = 2.776445 * sqrt(50)
    dist = summarize_distribution(odd_values, provenance=ProvenanceTag.MEASURED)
    expected_std = math.sqrt(250.0)
    expected_margin = 2.776445 * (expected_std / math.sqrt(5.0))
    assert dist.count == 5
    assert dist.invalid_count == 0
    assert dist.mean == pytest.approx(30.0, abs=1e-5)
    assert dist.median == pytest.approx(30.0, abs=1e-5)
    assert dist.std_dev == pytest.approx(expected_std, abs=1e-5)
    assert dist.p50 == pytest.approx(30.0, abs=1e-5)
    assert dist.p95 == pytest.approx(48.0, abs=1e-5)
    assert dist.p99 == pytest.approx(49.6, abs=1e-5)
    assert dist.ci95_low == pytest.approx(30.0 - expected_margin, abs=1e-4)
    assert dist.ci95_high == pytest.approx(30.0 + expected_margin, abs=1e-4)


def test_invalid_nan_and_inf_values_rejected_or_flagged() -> None:
    mixed = [10.0, float("nan"), 20.0, float("inf"), float("-inf"), None, 30.0]

    with pytest.raises(ValueError, match="Non-finite"):
        validate_finite_values(mixed, strict=True)

    with pytest.raises(ValueError, match="Non-finite"):
        percentile([1.0, float("nan"), 2.0], 50.0)

    dist = summarize_distribution(mixed, provenance=ProvenanceTag.MEASURED)
    assert dist.count == 3
    assert dist.invalid_count == 3
    assert dist.mean == pytest.approx(20.0)

    all_missing = summarize_distribution([None, None], provenance=ProvenanceTag.MEASURED)
    assert all_missing.count == 0
    assert all_missing.mean is None
    assert all_missing.provenance == ProvenanceTag.UNAVAILABLE


def test_repetition_group_protocol() -> None:
    too_few = summarize_repetition_group(
        repetition_group_id="grp-small",
        metric_name="output_tokens_per_sec",
        unit="tokens/s",
        run_values=[100.0, 102.0],
    )
    assert too_few.meets_minimum is False
    assert too_few.status == "INSUFFICIENT_REPETITIONS"

    noisy = summarize_repetition_group(
        repetition_group_id="grp-noisy",
        metric_name="output_tokens_per_sec",
        unit="tokens/s",
        run_values=[50.0, 100.0, 150.0],
    )
    assert noisy.meets_minimum is True
    assert noisy.high_variance is True
    assert noisy.status == "INCONCLUSIVE_HIGH_VARIANCE"

    stable = summarize_repetition_group(
        repetition_group_id="grp-stable",
        metric_name="output_tokens_per_sec",
        unit="tokens/s",
        run_values=[100.0, 101.0, 99.0],
    )
    assert stable.meets_minimum is True
    assert stable.high_variance is False
    assert stable.status == "READY_FOR_COMPARISON"
    assert any("do not automatically prove statistical significance" in n for n in stable.notes)
