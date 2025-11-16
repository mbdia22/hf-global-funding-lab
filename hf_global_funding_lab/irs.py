from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .curves import DeterministicCurve, year_fraction


@dataclass
class FixedFloatIRS:
    """
    Simple fixed-for-floating interest rate swap.

    - Payer of fixed, receiver of float, notionals in one currency.
    - Floating leg is modeled as par (i.e. expectation consistent with discount curve),
      which is sufficient to demonstrate curve mechanics and sensitivities.
    """

    notional: float
    fixed_rate: float  # annualized rate on ACT/365
    pay_fixed: bool
    payment_times: List[float]  # year fractions from start
    curve: DeterministicCurve

    def fixed_leg_pv(self) -> float:
        pv = 0.0
        prev = 0.0
        for t in self.payment_times:
            tau = year_fraction(prev, t)
            cf = self.notional * self.fixed_rate * tau
            pv += cf * self.curve.df(t)
            prev = t
        # Final notional exchange is ignored (typical for IRS)
        return float(pv)

    def float_leg_pv(self) -> float:
        """
        Par floating leg: PV is notional * (df(0) - df(T)).
        """
        if not self.payment_times:
            return 0.0
        t0 = 0.0
        t_end = self.payment_times[-1]
        df0 = self.curve.df(t0)
        dfT = self.curve.df(t_end)
        return float(self.notional * (df0 - dfT))

    def npv(self) -> float:
        fixed_pv = self.fixed_leg_pv()
        float_pv = self.float_leg_pv()
        if self.pay_fixed:
            # Pay fixed, receive float
            return float(float_pv - fixed_pv)
        return float(fixed_pv - float_pv)

    def par_rate(self) -> float:
        """
        Compute the par fixed rate that would make the swap zero NPV.
        """
        denom = 0.0
        prev = 0.0
        for t in self.payment_times:
            tau = year_fraction(prev, t)
            denom += tau * self.curve.df(t)
            prev = t
        float_pv = self.float_leg_pv()
        if denom == 0.0:
            return np.nan
        return float(float_pv / (self.notional * denom))



