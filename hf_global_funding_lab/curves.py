from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class DeterministicCurve:
    """
    Simple deterministic discount curve represented by (tenor, zero rate) pairs.

    Tenors are expressed in years; zero rates are continuously compounded.
    This is intentionally simple but realistic enough for funding and
    derivatives pricing examples.
    """

    tenors: np.ndarray  # in years
    zero_rates: np.ndarray  # continuous compounding, per annum
    name: str = ""

    def __post_init__(self) -> None:
        if self.tenors.shape != self.zero_rates.shape:
            raise ValueError("tenors and zero_rates must have the same shape")
        if np.any(self.tenors < 0.0):
            raise ValueError("tenors must be non-negative")

    @classmethod
    def flat(cls, rate: float, max_tenor: float = 30.0, n_points: int = 64, name: str = "") -> "DeterministicCurve":
        tenors = np.linspace(0.0, max_tenor, n_points)
        zero_rates = np.full_like(tenors, fill_value=rate, dtype=float)
        return cls(tenors=tenors, zero_rates=zero_rates, name=name)

    def zero_rate(self, t: float) -> float:
        """
        Interpolated continuous zero rate for maturity t (in years).
        Extrapolates flat beyond the curve ends.
        """
        if t <= self.tenors[0]:
            return float(self.zero_rates[0])
        if t >= self.tenors[-1]:
            return float(self.zero_rates[-1])
        return float(np.interp(t, self.tenors, self.zero_rates))

    def df(self, t: float) -> float:
        """
        Discount factor for maturity t (in years).
        """
        r = self.zero_rate(t)
        return float(np.exp(-r * t))

    def forward_rate(self, t1: float, t2: float) -> float:
        """
        Simple forward rate between t1 and t2 implied by discount factors.
        """
        if t2 <= t1:
            raise ValueError("Require t2 > t1 for forward rate")
        df1, df2 = self.df(t1), self.df(t2)
        return float(np.log(df1 / df2) / (t2 - t1))


def year_fraction(start: float, end: float, basis: str = "ACT/365") -> float:
    """
    Placeholder for a proper day-count convention.

    Here we assume inputs are expressed in years already, so this function
    mainly exists to keep the API realistic.
    """
    if end < start:
        raise ValueError("end must be >= start")
    if basis.upper() not in {"ACT/365", "ACT/360"}:
        raise ValueError(f"Unsupported basis: {basis}")
    return end - start


def build_spreaded_curve(base_curve: DeterministicCurve, spread: float, name: str | None = None) -> DeterministicCurve:
    """
    Construct a curve that is a parallel shift of the base curve by `spread`.

    This is useful to model funding spreads or credit spreads relative to
    a risk-free (OIS) curve.
    """
    tenors = np.array(base_curve.tenors, copy=True)
    zero_rates = np.array(base_curve.zero_rates + spread, copy=True)
    return DeterministicCurve(tenors=tenors, zero_rates=zero_rates, name=name or f"{base_curve.name}+{spread:.1e}")



