"""Periodic-review simulation using explicit inventory and cost assumptions."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from operator import index

import numpy as np

from .forecast import REVIEW_DAYS


@dataclass(frozen=True)
class Scenario:
    name: str
    extra_lead_days: int = 0
    demand_multiplier: float = 1.0


SCENARIOS = (
    Scenario("base"),
    Scenario("lead_delay_7d", extra_lead_days=7),
    Scenario("demand_up_20pct", demand_multiplier=1.2),
)
HOLDING_RATE = .25
SHORTAGE_PENALTY = .25


def scale_demand(demand, multiplier):
    # Round cumulative units so inflation is approximately 20% per SKU, even on low-volume days.
    cumulative = np.rint(np.cumsum(demand) * multiplier).astype(np.int64)
    return np.diff(cumulative, prepend=0)


def simulate(demand, review_targets, initial_stock, lead_days, unit_cost):
    if lead_days < 1 or initial_stock < 0 or not len(demand):
        raise ValueError("Supply a positive lead time, nonnegative stock, and a demand period.")
    if set(review_targets) != set(range(0, len(demand), REVIEW_DAYS)):
        raise ValueError("An order-up-to target is required for every weekly review.")
    arrivals = defaultdict(int)
    on_hand = initial_stock
    total_demand = filled = ordered = received = unit_days = stockout_days = 0
    for day, requested in enumerate(demand):
        requested = index(requested)
        if requested < 0:
            raise ValueError("Demand must be nonnegative.")
        arrival = arrivals.pop(day, 0)
        received += arrival
        on_hand += arrival
        if day in review_targets:
            position = on_hand + sum(arrivals.values())
            quantity = max(0, ceil(review_targets[day]) - position)
            if quantity:
                arrivals[day + lead_days] += quantity
                ordered += quantity

        sales = min(on_hand, requested)
        on_hand -= sales
        filled += sales
        total_demand += requested
        stockout_days += int(sales < requested)
        unit_days += on_hand

    lost = total_demand - filled
    holding = unit_days * unit_cost * HOLDING_RATE / 365
    shortage = lost * unit_cost * SHORTAGE_PENALTY
    in_transit = sum(arrivals.values())
    assert initial_stock + received == filled + on_hand and ordered == received + in_transit
    return {
        "demand_units": total_demand, "filled_units": filled, "lost_units": lost,
        "shortage_sku_days": stockout_days, "on_hand_unit_days": unit_days,
        "initial_on_hand_units": initial_stock, "ordered_units": ordered, "received_units": received,
        "ending_on_hand_units": on_hand, "ending_in_transit_units": in_transit,
        "holding_cost": holding, "shortage_cost": shortage, "scenario_cost": holding + shortage,
    }
