"""
Basic demo script for HF Global Funding Lab.

This is intentionally minimal but shows:
- Building simple curves
- Pricing an FX forward and FX swap
- Pricing an IRS and a CCS
- Running a toy funding optimization across two dealers and two entities
"""

from hf_global_funding_lab.curves import DeterministicCurve
from hf_global_funding_lab.fx import FXEnvironment, fx_swap_npv
from hf_global_funding_lab.irs import FixedFloatIRS
from hf_global_funding_lab.ccs import CrossCurrencySwap
from hf_global_funding_lab.funding_optimization import (
    DealerFundingCurve,
    FundingDemand,
    optimize_funding_linear,
)


def main() -> None:
    # 1. Curves
    usd_curve = DeterministicCurve.flat(0.03, name="USD_OIS")
    eur_curve = DeterministicCurve.flat(0.015, name="EUR_OIS")

    # 2. FX environment: EURUSD, with a small basis
    fx_env = FXEnvironment(
        base_ccy="EUR",
        quote_ccy="USD",
        spot=1.10,
        dom_curve=usd_curve,
        for_curve=eur_curve,
        basis=-0.0020,  # -20bp basis on EUR funding
    )

    t_1y = 1.0
    fwd_1y = fx_env.forward(t_1y)
    swap_pts_1y = fx_env.fx_swap_points(t_1y)

    print(f"1Y EURUSD forward: {fwd_1y:.4f} (swap points: {swap_pts_1y*1e4:.1f} pips)")

    npv_swap = fx_swap_npv(env=fx_env, notional_base=10_000_000, t_start=0.0, t_end=1.0)
    print(f"NPV of 1Y FX swap (10m EUR base): {npv_swap:,.2f} EUR-equivalent")

    # 3. IRS example
    payment_times = [0.5 * i for i in range(1, 9)]  # 4Y semi-annual
    irs = FixedFloatIRS(
        notional=50_000_000,
        fixed_rate=0.025,
        pay_fixed=True,
        payment_times=payment_times,
        curve=usd_curve,
    )
    print(f"IRS NPV (pay fixed 2.5% in USD): {irs.npv():,.2f}")
    print(f"IRS par rate: {irs.par_rate() * 100:.3f}%")

    # 4. CCS example: pay USD fixed, receive EUR float
    ccs = CrossCurrencySwap(
        notional_dom=50_000_000,  # USD
        fx_env=fx_env,
        fixed_rate_dom=0.03,
        pay_fixed_dom=True,
        pay_times_dom=payment_times,
        pay_times_for=payment_times,
        dom_curve=usd_curve,
        for_curve=eur_curve,
    )
    print(f"CCS NPV from USD perspective: {ccs.npv_domestic():,.2f} USD")

    # 5. Funding optimization: two entities, two dealers
    dealer_curves = [
        DealerFundingCurve(
            dealer="DealerA",
            entity="FundOffshore",
            tenors=usd_curve.tenors,
            rates=0.01 + 0.0005 * usd_curve.tenors,
        ),
        DealerFundingCurve(
            dealer="DealerB",
            entity="FundOffshore",
            tenors=usd_curve.tenors,
            rates=0.011 + 0.0003 * usd_curve.tenors,
        ),
        DealerFundingCurve(
            dealer="DealerA",
            entity="FundOnshore",
            tenors=usd_curve.tenors,
            rates=0.009 + 0.0007 * usd_curve.tenors,
        ),
    ]

    demands = [
        FundingDemand(entity="FundOffshore", currency="USD", tenor=0.5, amount=40_000_000),
        FundingDemand(entity="FundOnshore", currency="USD", tenor=1.0, amount=20_000_000),
    ]

    dealer_limits = {
        ("DealerA", "FundOffshore"): 30_000_000,
        ("DealerB", "FundOffshore"): 20_000_000,
        ("DealerA", "FundOnshore"): 50_000_000,
    }

    result = optimize_funding_linear(demands, dealer_curves, dealer_limits)

    print("\nFunding allocation (dealer, entity) -> amount:")
    for key, amt in result.allocation.items():
        if amt == 0.0:
            continue
        print(f"  {key}: {amt:,.0f}")
    print(f"Total funding cost: {result.total_cost:,.2f}")


if __name__ == "__main__":
    main()


