from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .curves import DeterministicCurve


@dataclass
class ParallelShiftScenario:
    """
    Parallel rate shock scenario applied to a curve.
    """

    shift_bp: float  # basis points

    def apply(self, curve: DeterministicCurve) -> DeterministicCurve:
        shift = self.shift_bp / 1e4
        return DeterministicCurve(
            tenors=np.array(curve.tenors, copy=True),
            zero_rates=np.array(curve.zero_rates + shift, copy=True),
            name=f"{curve.name}_shift_{self.shift_bp:+.0f}bp",
        )


@dataclass
class BasisShockScenario:
    """
    Shock to cross-currency basis, modeled as a simple additive spread.
    """

    basis_shift_bp: float

    def apply_to_basis(self, basis: float) -> float:
        return basis + self.basis_shift_bp / 1e4


def scenario_grid(
    base_curve: DeterministicCurve,
    shocks_bp: list[int],
    fn: Callable[[DeterministicCurve], float],
) -> dict[int, float]:
    """
    Evaluate a scalar function of a curve under multiple parallel shocks.

    Useful to quickly see PV01-style sensitivities for swaps or CCS.
    """
    out: dict[int, float] = {}
    for shock in shocks_bp:
        scen = ParallelShiftScenario(shift_bp=shock)
        shifted = scen.apply(base_curve)
        out[shock] = fn(shifted)
    return out



