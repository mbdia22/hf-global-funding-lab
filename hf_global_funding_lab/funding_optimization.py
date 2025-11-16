from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class DealerFundingCurve:
    """
    Simple representation of a dealer's term funding levels for a given entity.

    - rates: funding spreads (over some benchmark) for given tenors.
    """

    dealer: str
    entity: str
    tenors: np.ndarray  # in years
    rates: np.ndarray  # annualized, simple compounding

    def rate_for_tenor(self, t: float) -> float:
        if t <= self.tenors[0]:
            return float(self.rates[0])
        if t >= self.tenors[-1]:
            return float(self.rates[-1])
        return float(np.interp(t, self.tenors, self.rates))


@dataclass
class FundingDemand:
    """
    Funding demand for a given entity, currency, and tenor.
    """

    entity: str
    currency: str
    tenor: float  # years
    amount: float  # positive = needs funding


@dataclass
class FundingAllocationResult:
    total_cost: float
    allocation: Dict[Tuple[str, str], float]  # (dealer, entity) -> amount


def optimize_funding_linear(
    demands: List[FundingDemand],
    dealer_curves: List[DealerFundingCurve],
    dealer_limits: Dict[Tuple[str, str], float],
) -> FundingAllocationResult:
    """
    Extremely simple funding optimization:

    - Objective: minimize total funding cost (rate * amount * tenor)
    - Subject to:
      - Each entity's demand is fully met.
      - Dealer/entity allocations do not exceed dealer_limits.

    This is solved greedily (like a multi-dealer barrel of funding) rather than
    via a full-blown LP, but the intent is clear and can be upgraded.
    """
    # Group dealer curves by (dealer, entity)
    curve_map: Dict[Tuple[str, str], DealerFundingCurve] = {
        (c.dealer, c.entity): c for c in dealer_curves
    }

    allocation: Dict[Tuple[str, str], float] = {(k[0], k[1]): 0.0 for k in curve_map.keys()}
    total_cost = 0.0

    for demand in demands:
        remaining = demand.amount

        # Rank dealers by cost for this entity and tenor
        candidates: List[Tuple[Tuple[str, str], float]] = []
        for key, curve in curve_map.items():
            dealer, entity = key
            if entity != demand.entity:
                continue
            rate = curve.rate_for_tenor(demand.tenor)
            candidates.append((key, rate))

        if not candidates:
            raise ValueError(f"No dealer curves for entity {demand.entity}")

        candidates.sort(key=lambda x: x[1])  # cheapest first

        for key, rate in candidates:
            limit = dealer_limits.get(key, np.inf)
            used = allocation[key]
            capacity = max(0.0, limit - used)
            if capacity <= 0.0:
                continue
            take = min(capacity, remaining)
            if take <= 0.0:
                continue
            allocation[key] += take
            total_cost += take * rate * demand.tenor
            remaining -= take
            if remaining <= 1e-9:
                break

        if remaining > 1e-6:
            raise ValueError(f"Unmet funding demand for entity {demand.entity}: {remaining}")

    return FundingAllocationResult(total_cost=total_cost, allocation=allocation)



