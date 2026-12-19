# test_stage9b.py
# WHY: unit tests for P2 ordering, market factor estimator, city-size rules,
# budget status and cheap-listing warning.

import numpy as np

from stage9b_utils import (
    apply_cqr_and_scale,
    budget_status,
    cheap_listing_warning,
    city_size_flag,
    estimate_market_factor,
    studio_sample_flag,
)


def test_p2_ordering():
    # correct: deltas in snapshot euros first, then scale
    q10, q50, q90 = apply_cqr_and_scale(500, 600, 700, 10, 30, 1.2)
    assert abs(q10 - (490 * 1.2)) < 1e-9, q10
    assert abs(q50 - (600 * 1.2)) < 1e-9, q50
    assert abs(q90 - (730 * 1.2)) < 1e-9, q90
    # wrong order would give 500*1.2 - 10 = 590 for q10
    assert abs(q10 - 590.0) > 1.0
    # sorting prevents crossing
    q10c, q50c, q90c = apply_cqr_and_scale(700, 600, 500, 0, 0, 1.0)
    assert q10c <= q50c <= q90c
    print("[test] P2 ordering passed")


def test_estimate_market_factor():
    actuals = [100.0, 110.0, 90.0]
    preds = [100.0, 100.0, 100.0]
    factor, mad = estimate_market_factor(actuals, preds, m=3.0, prior=1.2)
    # ratios [1.0,1.1,0.9] median=1.0, k=3 => (3*1.0+3*1.2)/6=1.1
    assert abs(factor - 1.1) < 1e-9, factor
    assert abs(mad - 0.1) < 1e-9, mad
    print("[test] estimate_market_factor passed")


def test_city_size_and_studio_flags():
    assert city_size_flag(99) == "insufficient data"
    assert city_size_flag(100) == "low confidence"
    assert city_size_flag(299) == "low confidence"
    assert city_size_flag(300) == "normal"
    assert studio_sample_flag(99) == "low studio-sample confidence"
    assert studio_sample_flag(100) == "normal"
    print("[test] city-size and studio flags passed")


def test_budget_status():
    assert budget_status(900, 1000) == "within"
    assert budget_status(1100, 1000) == "tight"
    assert budget_status(1200, 1000) == "over"
    print("[test] budget_status passed")


def test_cheap_warning():
    # threshold = 0.75 * (500 * 1.14) = 427.5
    assert cheap_listing_warning(400, 500, 1.14) is True
    assert cheap_listing_warning(430, 500, 1.14) is False
    print("[test] cheap_listing_warning passed")


if __name__ == "__main__":
    test_p2_ordering()
    test_estimate_market_factor()
    test_city_size_and_studio_flags()
    test_budget_status()
    test_cheap_warning()
    print("[test] all Stage 9b unit tests passed")