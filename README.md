# Options Greeks & Interest Rate Risk Dashboard

A market-risk project computing Black-Scholes Greeks for an options book and
DV01/duration for a bond portfolio, with both a static report/chart pipeline
and a live interactive dashboard.

## What it does

**Options book (Black-Scholes)**
- Price, Delta, Gamma, Vega, Theta, Rho — per position and aggregated at the portfolio level
- Vega converted to "per 1 vol point," Theta to "per day," Rho to "per 1% rate move" (the conventions used on real desks)
- Delta/Gamma profile chart across a range of spot prices

**Bond portfolio (fixed income)**
- Price from yield-to-maturity, Macaulay Duration, Modified Duration
- DV01 via bump-and-reprice (±1bp), the standard transparent approach
- Full-reprice P&L under parallel yield curve shocks (not just duration-approximated)

**Combined risk view**
- A spot-shock x rate-shock P&L heatmap across both books together — the kind of
  cross-asset view a market risk desk actually needs (an options book and a
  bond book react to correlated but distinct market moves)

**Two ways to run it**
1. `main.py` — non-interactive: prints tables to console, saves charts + a text report to `output/`
2. `streamlit_app.py` — interactive: sliders for spot/vol/rate update every metric, table, and chart live

## Project structure

```
greeks_dashboard/
├── options/
│   └── black_scholes.py    # BS pricing + Greeks, options book aggregation
├── bonds/
│   └── bond_risk.py         # bond pricing, duration, DV01, rate shock P&L
├── scenarios.py               # combined spot/vol/rate scenario grid
├── main.py                     # static report + chart pipeline
├── streamlit_app.py             # interactive dashboard
└── output/                        # generated charts + report (from main.py)
```

## Running it

```bash
pip install numpy pandas scipy matplotlib streamlit

# Static report + charts
python main.py

# Interactive dashboard
streamlit run streamlit_app.py
```

## Sample book (edit to reflect anything you want to analyze)

- **Options**: 4 positions — long ATM call, short OTM put, long OTM call, short ITM call — across two expiries
- **Bonds**: a 2Y / 5Y / 10Y government-bond-style ladder with different coupons and yields

Edit the `option_book` and `bond_portfolio` lists at the top of `main.py` or
`streamlit_app.py` to model a different book. Each `OptionPosition` and `Bond`
is a plain dataclass, so adding positions is just appending to the list.

## Known simplifications (be ready to discuss in an interview)

- **Black-Scholes assumes constant volatility and a lognormal underlying.**
  Real markets show volatility skew/smile — a production Greeks engine would
  use a vol surface (different vol per strike/expiry) rather than one flat vol.
- **Bond pricing assumes a flat yield curve per bond**, not a full term
  structure, and ignores day-count conventions and credit spread.
- **DV01 here is bump-and-reprice**, which is robust but computationally
  heavier than an analytical approximation; that trade-off is intentional —
  it stays correct even for irregular cashflows where the analytical shortcut breaks down.
- **The options and bonds are independent books** in this model — no attempt
  is made to capture cross-asset correlation in the combined heatmap beyond
  applying both shocks simultaneously.

## Extending this further

- Replace the flat vol/flat yield curve with a real vol surface / yield curve (bootstrap from market quotes)
- Add Vanna, Volga, and Charm for a more complete options risk picture
- Add convexity alongside duration for the bond portfolio (duration alone
  under-hedges for large rate moves)
- Add a P&L attribution view: how much of today's P&L came from delta vs. gamma vs. theta vs. vega
- Persist the book to a small database and add position entry/editing in the Streamlit UI
