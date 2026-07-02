"""
main.py
-------
End-to-end demo of the Options Greeks & Interest Rate Risk Dashboard
(non-interactive version — see streamlit_app.py for the interactive UI).

1. Define a sample options book and a sample bond portfolio
2. Compute Greeks per position and at the portfolio level
3. Compute duration / modified duration / DV01 per bond and at the portfolio level
4. Run combined spot/vol/rate scenario shocks
5. Save charts and a text summary report to ./output/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from options.black_scholes import OptionPosition, price_book, bs_greeks
from bonds.bond_risk import Bond, analyze_bond_portfolio, rate_shock_pnl
from scenarios import combined_scenario_pnl

OUTDIR = "output"
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Market parameters & sample book
# ---------------------------------------------------------------------------
SPOT = 100.0        # current underlying price
RATE = 0.065         # risk-free / discounting rate (6.5%, illustrative INR rate env)
VOL = 0.22            # implied volatility (22%)

option_book = [
    OptionPosition(name="Long Call ATM",  option_type="call", strike=100, expiry_years=0.5, quantity=10),
    OptionPosition(name="Short Put OTM",  option_type="put",  strike=90,  expiry_years=0.5, quantity=-10),
    OptionPosition(name="Long Call OTM",  option_type="call", strike=110, expiry_years=1.0, quantity=5),
    OptionPosition(name="Short Call ITM", option_type="call", strike=95,  expiry_years=0.25, quantity=-8),
]

bond_portfolio = [
    Bond(name="2Y GOI Bond",  face_value=1000, coupon_rate=0.070, years_to_maturity=2,  ytm=0.068, quantity=500),
    Bond(name="5Y GOI Bond",  face_value=1000, coupon_rate=0.072, years_to_maturity=5,  ytm=0.071, quantity=300),
    Bond(name="10Y GOI Bond", face_value=1000, coupon_rate=0.074, years_to_maturity=10, ytm=0.073, quantity=200),
]

# ---------------------------------------------------------------------------
# 2. Options Greeks
# ---------------------------------------------------------------------------
opt_df, opt_totals = price_book(option_book, SPOT, RATE, VOL)

print("=== Options Book: Per-Position Greeks ===")
print(opt_df.round(2).to_string(index=False))
print("\n=== Options Book: Portfolio Totals ===")
for k, v in opt_totals.items():
    print(f"{k}: {v:,.2f}")
print()

# ---------------------------------------------------------------------------
# 3. Bond duration & DV01
# ---------------------------------------------------------------------------
bond_df, bond_totals = analyze_bond_portfolio(bond_portfolio)

print("=== Bond Portfolio: Per-Bond Risk Metrics ===")
print(bond_df.to_string(index=False))
print("\n=== Bond Portfolio: Totals ===")
for k, v in bond_totals.items():
    print(f"{k}: {v:,.2f}")
print()

rate_shock_df = rate_shock_pnl(bond_portfolio)
print("=== Bond Portfolio: Parallel Rate Shock P&L (full reprice) ===")
print(rate_shock_df.to_string(index=False))
print()

# ---------------------------------------------------------------------------
# 4. Combined scenario grid (spot x rate, vol held constant here for the chart)
# ---------------------------------------------------------------------------
scenario_df, base_value = combined_scenario_pnl(
    option_book, bond_portfolio, SPOT, RATE, VOL,
    spot_shocks_pct=(-15, -10, -5, 0, 5, 10, 15),
    vol_shocks_pct=(0,),
    rate_shocks_bp=(-100, -50, 0, 50, 100),
)
print(f"Base combined book value: {base_value:,.2f}\n")
print("=== Combined Scenario Grid (spot % x rate bp) — total P&L ===")
pivot = scenario_df.pivot(index="spot_shock_pct", columns="rate_shock_bp", values="total_pnl")
print(pivot.to_string())
print()

# ---------------------------------------------------------------------------
# 5. Charts
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")

# Chart 1: Delta and Gamma profile across a range of spot prices (portfolio-level)
spot_range = np.linspace(SPOT * 0.7, SPOT * 1.3, 100)
deltas, gammas = [], []
for s in spot_range:
    _, totals = price_book(option_book, s, RATE, VOL)
    deltas.append(totals["delta"])
    gammas.append(totals["gamma"])

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(spot_range, deltas, color="#4C72B0", linewidth=2, label="Portfolio Delta")
ax1.set_xlabel("Underlying Spot Price")
ax1.set_ylabel("Delta", color="#4C72B0")
ax1.axvline(SPOT, color="gray", linestyle=":", linewidth=1, label="Current spot")
ax2 = ax1.twinx()
ax2.plot(spot_range, gammas, color="#C44E52", linewidth=2, label="Portfolio Gamma")
ax2.set_ylabel("Gamma", color="#C44E52")
ax1.set_title("Options Book: Delta & Gamma vs. Underlying Spot Price")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "delta_gamma_profile.png"), dpi=150)
plt.close(fig)

# Chart 2: Bond portfolio value under parallel rate shocks (full reprice vs. duration approx)
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#C44E52" if v < 0 else "#55A868" for v in rate_shock_df["pnl"]]
ax.bar(rate_shock_df["shock_bp"].astype(str) + "bp", rate_shock_df["pnl"], color=colors)
ax.set_title("Bond Portfolio P&L Under Parallel Rate Shocks (Full Reprice)")
ax.set_xlabel("Yield Curve Shock")
ax.set_ylabel("P&L")
ax.axhline(0, color="black", linewidth=0.8)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "bond_rate_shock_pnl.png"), dpi=150)
plt.close(fig)

# Chart 3: Combined scenario heatmap (spot % x rate bp)
fig, ax = plt.subplots(figsize=(9, 5.5))
im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([f"{c:+d}bp" for c in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([f"{i:+d}%" for i in pivot.index])
ax.set_xlabel("Rate Shock")
ax.set_ylabel("Spot Shock")
ax.set_title("Combined Book P&L Heatmap: Spot Shock x Rate Shock")
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i, j]:,.0f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="Total P&L")
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "combined_scenario_heatmap.png"), dpi=150)
plt.close(fig)

print(f"Charts saved to ./{OUTDIR}/")

# ---------------------------------------------------------------------------
# 6. Text summary report
# ---------------------------------------------------------------------------
lines = []
lines.append("OPTIONS GREEKS & INTEREST RATE RISK - SUMMARY REPORT")
lines.append("=" * 55)
lines.append(f"Market: Spot={SPOT}, Rate={RATE*100:.2f}%, Vol={VOL*100:.1f}%\n")

lines.append("OPTIONS BOOK — PORTFOLIO GREEKS")
for k, v in opt_totals.items():
    lines.append(f"  {k}: {v:,.2f}")
lines.append("")

lines.append("BOND PORTFOLIO — RISK METRICS")
for k, v in bond_totals.items():
    lines.append(f"  {k}: {v:,.2f}")
lines.append("")

lines.append("BOND PORTFOLIO — PARALLEL RATE SHOCK P&L")
lines.append(rate_shock_df.to_string(index=False))
lines.append("")

lines.append("COMBINED SCENARIO GRID (Total P&L, spot % x rate bp)")
lines.append(pivot.to_string())
lines.append("")

lines.append("NOTES")
lines.append("- Options book and bond portfolio are illustrative sample positions.")
lines.append("- Bond pricing assumes a flat yield curve per bond and even coupon periods;")
lines.append("  no day-count convention or credit spread modeling is applied.")
lines.append("- DV01 is computed by bump-and-reprice (+/-1bp), the standard transparent")
lines.append("  approach, rather than a purely analytical approximation.")
lines.append("- Vega and Rho are converted to 'per 1 vol point' and 'per 1% rate move'")
lines.append("  conventions; Theta is converted to 'per day' from the raw per-year figure.")

with open(os.path.join(OUTDIR, "summary_report.txt"), "w") as f:
    f.write("\n".join(lines))

print(f"Full summary report written to ./{OUTDIR}/summary_report.txt")
