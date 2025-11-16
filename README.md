## HF Global Funding Lab

**HF Global Funding Lab** is a Python toolkit that mimics a hedge fund's treasury and portfolio finance analytics stack.

It is designed to showcase:
- **Derivatives pricing competence**: FX forwards, FX swaps, cross-currency swaps (CCS), and vanilla interest rate swaps (IRS) on top of yield curves.
- **Funding and liquidity awareness**: explicit modeling of funding spreads, cross-currency basis, and collateral/CSA assumptions.
- **Cross-entity and cross-region thinking**: ability to allocate funding and hedges across multiple booking entities, currencies, and dealers.

This is not a toy “Black–Scholes-only” project; it focuses on **funding, liquidity, and curve mechanics**, the things real hedge fund treasury and PF desks care about.

---

## Conceptual overview

The project is structured around three layers:

1. **Market & curve layer**
   - Yield curves by currency (OIS, IBOR, or synthetic)
   - FX spot and FX forwards
   - Cross-currency basis and credit/funding spreads

2. **Derivatives pricing layer**
   - Pricing of:
     - FX forwards & FX swaps via covered interest parity (with basis)
     - Cross-currency swaps as coupled legs on different curves
     - Single-currency interest rate swaps on a chosen curve
   - Cashflow generation, discounting, and sensitivity hooks.

3. **Funding optimization layer**
   - Multiple entities (e.g. offshore fund, onshore fund, SPVs)
   - Multiple dealers and term structures for financing (repo / margin)
   - Optimization to minimize all-in funding cost subject to:
     - Regulatory or internal limits per dealer/entity
     - Liquidity buffers and stress scenarios

---

## High-level use cases

- **Portfolio Finance / Treasury Desk**
  - Compare **all-in funding costs** across dealers and currencies.
  - Evaluate the impact of **cross-currency basis** on hedged positions.
  - Run simple **stress tests** on rates, FX, and haircuts.

- **Cross-currency funding trades**
  - Price synthetic funding via FX swaps/CCS vs. direct funding.
  - Quantify the P&L impact of basis moves on existing trades.

- **Interview / portfolio showcase**
  - Demonstrates fluency in:
    - Curve construction & discounting
    - FX & cross-currency derivatives
    - Funding optimization and liquidity constraints

---

## Installation

```bash
git clone <this-repo-url>
cd hf-global-funding-lab
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Project layout

- `hf_global_funding_lab/`
  - `curves.py` – yield curve objects and discount factor utilities
  - `fx.py` – FX spot/forward models and FX swap pricing
  - `ccs.py` – cross-currency swap cashflows and pricing
  - `irs.py` – vanilla interest rate swap cashflows and pricing
  - `funding_optimization.py` – funding allocation and optimization engine
  - `scenarios.py` – simple stress and scenario generators
- `examples/`
  - (to be added) Notebooks/scripts showing realistic PF/Treasury workflows

---

## Next steps

- Flesh out the derivatives pricing layer:
  - FX swap term-structure analytics with cross-currency basis
  - CCS pricing with choice of collateral currency and funding curve
- Implement a first funding optimization problem:
  - Allocate repo across 2–3 dealers for a long equity book
  - Allow synthetic USD funding via EUR/JPY FX swaps
- Add examples illustrating:
  - “Cheapest-to-fund” analysis by currency and dealer
  - P&L attribution to rates vs. FX vs. basis


