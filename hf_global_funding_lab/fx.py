from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import DeterministicCurve


@dataclass
class FXEnvironment:
    """
    Container for FX spot and curves in two currencies.

    - spot: quoted as units of quote_ccy per 1 unit of base_ccy (e.g. EURUSD 1.07)
    - dom_curve: discount curve for the quote currency (domestic)
    - for_curve: discount curve for the base currency (foreign)
    - basis: optional cross-currency basis spread (applied to foreign curve)
    """

    base_ccy: str
    quote_ccy: str
    spot: float
    dom_curve: DeterministicCurve
    for_curve: DeterministicCurve
    basis: float = 0.0  # applied as a parallel shift to the foreign curve zero rates

    def forward(self, t: float) -> float:
        """
        FX forward via covered interest parity, including an optional
        cross-currency basis on the foreign curve.
        """
        df_dom = self.dom_curve.df(t)
        # Apply basis as a parallel shift on the foreign curve on the fly
        r_for = self.for_curve.zero_rate(t) + self.basis
        df_for = float(np.exp(-r_for * t))
        return float(self.spot * df_for / df_dom)

    def fx_swap_points(self, t: float) -> float:
        """
        Simple swap points (forward - spot) for a given maturity t (years).
        """
        fwd = self.forward(t)
        return float(fwd - self.spot)


def fx_swap_npv(
    env: FXEnvironment,
    notional_base: float,
    t_start: float,
    t_end: float,
) -> float:
    """
    NPV of a simple FX swap (lend base, borrow quote at t_start; reverse at t_end)
    as seen from the perspective of the base currency.

    Here we treat the swap as:
    - At t_start: deliver base notional, receive spot * notional in quote
    - At t_end: receive base notional back, pay forward * notional in quote

    We discount quote cashflows on the domestic curve and convert via spot.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be > t_start")

    # For simplicity we assume both legs exchange notionals only at t_start and t_end.
    # More detailed implementations could include interest on each side.
    df_dom_start = env.dom_curve.df(t_start)
    df_dom_end = env.dom_curve.df(t_end)

    # Quote-currency cashflows
    spot = env.spot
    fwd = env.forward(t_end)

    # At t_start: receive spot * notional_base (quote ccy)
    c_start_quote = spot * notional_base
    # At t_end: pay fwd * notional_base (quote ccy)
    c_end_quote = -fwd * notional_base

    # Discount and convert back into base using spot (simplification)
    npv_quote = c_start_quote * df_dom_start + c_end_quote * df_dom_end
    npv_base = npv_quote / spot
    return float(npv_base)



