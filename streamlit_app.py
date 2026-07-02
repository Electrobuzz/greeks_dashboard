"""
streamlit_app.py
-----------------
Interactive dashboard: adjust spot price, volatility, and interest rate
with sliders and watch the options book Greeks and bond portfolio DV01/
duration update live. This is the "real-time sensitivity" interactive
piece referenced in the project brief.

Run:
    streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from options.black_scholes import OptionPosition, price_book
from bonds.bond_risk import Bond, analyze_bond_portfolio, rate_shock_pnl
from scenarios import combined_scenario_pnl

st.set_page_config(page_title="Market Risk Dashboard", layout="wide")
st.title("Options Greeks & Interest Rate Risk Dashboard")
st.caption("Adjust market parameters in the sidebar to see live Greeks, DV01, and scenario P&L.")

# ---------------------------------------------------------------------------
# Sidebar: market parameters (live inputs)
# ---------------------------------------------------------------------------
st.sidebar.header("Market Parameters")
spot = st.sidebar.slider("Underlying Spot Price", 50.0, 150.0, 100.0, 0.5)
rate = st.sidebar.slider("Risk-Free / Discount Rate (%)", 1.0, 12.0, 6.5, 0.1) / 100
vol = st.sidebar.slider("Implied Volatility (%)", 5.0, 60.0, 22.0, 0.5) / 100

st.sidebar.header("Scenario Shock (for the heatmap)")
spot_range_pct = st.sidebar.slider("Spot shock range (%)", 5, 30, 15)
rate_range_bp = st.sidebar.slider("Rate shock range (bp)", 25, 200, 100)

# ---------------------------------------------------------------------------
# Fixed sample book (edit here to reflect a real book)
# ---------------------------------------------------------------------------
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
# Live computation
# ---------------------------------------------------------------------------
opt_df, opt_totals = price_book(option_book, spot, rate, vol)
bond_df, bond_totals = analyze_bond_portfolio(bond_portfolio)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Options Book Value", f"{opt_totals['price']:,.0f}")
col2.metric("Portfolio Delta", f"{opt_totals['delta']:,.1f}")
col3.metric("Portfolio Gamma", f"{opt_totals['gamma']:,.2f}")
col4.metric("Portfolio Vega (per vol pt)", f"{opt_totals['vega']:,.1f}")

col5, col6, col7 = st.columns(3)
col5.metric("Bond Portfolio Value", f"{bond_totals['total_market_value']:,.0f}")
col6.metric("Portfolio DV01", f"{bond_totals['portfolio_dv01']:,.2f}")
col7.metric("Portfolio Modified Duration", f"{bond_totals['portfolio_modified_duration_yrs']:.2f} yrs")

st.subheader("Options Book — Position Detail")
st.dataframe(opt_df.round(2), use_container_width=True)

st.subheader("Bond Portfolio — Position Detail")
st.dataframe(bond_df, use_container_width=True)

# ---------------------------------------------------------------------------
# Delta / Gamma profile chart (live, based on current vol/rate)
# ---------------------------------------------------------------------------
st.subheader("Delta & Gamma Profile vs. Spot")
spot_grid = np.linspace(spot * 0.7, spot * 1.3, 80)
deltas, gammas = [], []
for s in spot_grid:
    _, totals = price_book(option_book, s, rate, vol)
    deltas.append(totals["delta"])
    gammas.append(totals["gamma"])

fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.plot(spot_grid, deltas, color="#4C72B0", label="Delta")
ax1.axvline(spot, color="gray", linestyle=":", label="Current spot")
ax1.set_xlabel("Spot Price")
ax1.set_ylabel("Delta", color="#4C72B0")
ax2 = ax1.twinx()
ax2.plot(spot_grid, gammas, color="#C44E52", label="Gamma")
ax2.set_ylabel("Gamma", color="#C44E52")
fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
st.pyplot(fig)

# ---------------------------------------------------------------------------
# Bond rate shock P&L
# ---------------------------------------------------------------------------
st.subheader("Bond Portfolio P&L Under Parallel Rate Shocks")
shocks = [-rate_range_bp, -rate_range_bp // 2, 0, rate_range_bp // 2, rate_range_bp]
shock_df = rate_shock_pnl(bond_portfolio, shock_bp_list=shocks)
st.dataframe(shock_df, use_container_width=True)

fig2, ax = plt.subplots(figsize=(9, 4))
colors = ["#C44E52" if v < 0 else "#55A868" for v in shock_df["pnl"]]
ax.bar(shock_df["shock_bp"].astype(str) + "bp", shock_df["pnl"], color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("P&L")
st.pyplot(fig2)

# ---------------------------------------------------------------------------
# Combined scenario heatmap
# ---------------------------------------------------------------------------
st.subheader("Combined Book P&L Heatmap: Spot Shock x Rate Shock")
scenario_df, base_value = combined_scenario_pnl(
    option_book, bond_portfolio, spot, rate, vol,
    spot_shocks_pct=np.linspace(-spot_range_pct, spot_range_pct, 7).astype(int),
    vol_shocks_pct=(0,),
    rate_shocks_bp=np.linspace(-rate_range_bp, rate_range_bp, 5).astype(int),
)
pivot = scenario_df.pivot(index="spot_shock_pct", columns="rate_shock_bp", values="total_pnl")
st.dataframe(pivot, use_container_width=True)
st.caption(f"Base combined book value: {base_value:,.0f}")

st.markdown("---")
st.caption(
    "Sample book for demonstration. Bond pricing assumes a flat yield curve per bond "
    "and even coupon periods. DV01 computed by bump-and-reprice (+/-1bp)."
)
