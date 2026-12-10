import numpy as np
import pytest

from retailiq_planning.inventory import SCENARIOS
from retailiq_planning.purchasing import (
    allocate_orders,
    price_in_cents,
    projected_shortage,
    simulate_purchase_period,
)


def test_order_allocation_respects_discrete_budget_and_prioritizes_shortage():
    request, prices = [4, 4], [100, 200]
    assert price_in_cents(1.005) == 101
    assert allocate_orders(request, prices, 0) == [0, 0]
    assert allocate_orders(request, prices, 500) == [3, 1]
    assert allocate_orders(request, prices, 500, [0, 3]) == [1, 2]
    assert allocate_orders(request, prices, 500, [4, 4]) == [4, 0]
    assert allocate_orders(request, prices, 1200, [0, 3]) == request


def test_projected_shortage_counts_only_days_a_new_order_can_cover():
    assert projected_shortage([3, 3, 3, 3], 1, {2: 2}, receipt_lag=2) == 4
    assert projected_shortage([3, 3, 3, 3], 12, {}, receipt_lag=2) == 0


@pytest.mark.parametrize("prioritize", (False, True))
def test_purchase_cap_is_enforced_at_each_review_and_delayed_stock_stays_in_transit(prioritize):
    history = np.ones((21, 1), dtype=np.int64)
    params = (history, [2], [100], 7, 21)
    base, base_reviews = simulate_purchase_period(*params, SCENARIOS[0], weekly_cap=200, prioritize=prioritize)
    delayed, delayed_reviews = simulate_purchase_period(*params, SCENARIOS[1], weekly_cap=200, prioritize=prioritize)
    assert [review["purchase_cents"] for review in base_reviews] == [200, 200]
    assert [review["purchase_cents"] for review in delayed_reviews] == [200, 200]
    assert base["filled_units"] == 13
    assert delayed["filled_units"] == 11
    assert base["ending_in_transit_units"] == 0
    assert delayed["ending_in_transit_units"] == 2

    altered = history.copy()
    altered[7:] *= 10
    _, changed_reviews = simulate_purchase_period(
        altered, [2], [100], 7, 21, SCENARIOS[0], weekly_cap=200, prioritize=prioritize,
    )
    assert changed_reviews[0] == base_reviews[0]
