from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .curves import DeterministicCurve, year_fraction
from .fx import FXEnvironment


@dataclass
class CrossCurrencySwap:
    """
    Very simplified cross-currency swap:

    - Pay fixed in domestic (quote) currency
    - Receive float in foreign (base) currency
    - Notionals exchanged at inception and maturity.

    This is enough to illustrate how cross-currency basis and collateral
    assumptions feed into pricing at a hedge fund.
    """

    notional_dom: float
    fx_env: FXEnvironment
    fixed_rate_dom: float
    pay_fixed_dom: bool
    pay_times_dom: List[float]
    pay_times_for: List[float]
    dom_curve: DeterministicCurve
    for_curve: DeterministicCurve

    def _dom_fixed_leg_pv(self) -> float:
        pv = 0.0
        prev = 0.0
        for t in self.pay_times_dom:
            tau = year_fraction(prev, t)
            cf = self.notional_dom * self.fixed_rate_dom * tau
            pv += cf * self.dom_curve.df(t)
            prev = t
        # notionals exchanged:
        spot = self.fx_env.spot
        notional_for = self.notional_dom / spot
        # At t=0: pay/receive domestic notional, receive/pay foreign notional (ignored for PV)
        # At maturity, convert foreign notional back at forward and settle domestic.
        if self.pay_times_dom:
            T = self.pay_times_dom[-1]
            fwd = self.fx_env.forward(T)
            dom_from_for = notional_for * fwd
            # We receive domestic notional back and deliver foreign notional converted at fwd.
            pv += (self.notional_dom - dom_from_for) * self.dom_curve.df(T)
        return float(pv)

    def _for_float_leg_pv_in_dom(self) -> float:
        """
        Float leg in foreign currency, converted to domestic via FX forwards.
        """
        if not self.pay_times_for:
            return 0.0
        t0 = 0.0
        t_end = self.pay_times_for[-1]

        # Par-floating leg PV in foreign currency
        df0 = self.for_curve.df(t0)
        dfT = self.for_curve.df(t_end)
        spot = self.fx_env.spot
        notional_for = self.notional_dom / spot
        pv_for = notional_for * (df0 - dfT)

        # Convert PV in foreign currency to domestic using spot (simplification).
        return float(pv_for * spot)

    def npv_domestic(self) -> float:
        """
        NPV of the CCS from the domestic (quote currency) perspective.
        """
        fixed_pv = self._dom_fixed_leg_pv()
        float_pv_dom = self._for_float_leg_pv_in_dom()

        if self.pay_fixed_dom:
            return float(float_pv_dom - fixed_pv)
        return float(fixed_pv - float_pv_dom)



