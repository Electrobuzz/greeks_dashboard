"""
bond_risk.py
------------
Fixed-coupon bond pricing and interest-rate risk metrics:
- Price (from yield-to-maturity)
- Macaulay Duration
- Modified Duration
- DV01 (dollar value of a 1 basis point move), computed by bump-and-reprice,
  which is the standard, transparent approach used on real desks (as opposed
  to a purely analytical approximation) because it works even when cashflow
  timing or day-count conventions get complicated.

Simplifications: flat yield curve (single YTM per bond), no day-count
convention adjustments (assumes even periods), no credit spread modeling.
These would be the first things to extend for production use — see README.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Bond:
    """A single fixed-coupon bond position."""
    name: str
    face_value: float
    coupon_rate: float     # annual coupon rate, e.g. 0.06 for 6%
    years_to_maturity: float
    ytm: float              # annual yield to maturity, e.g. 0.065 for 6.5%
    frequency: int = 2       # coupon payments per year (2 = semi-annual)
    quantity: int = 1         # number of bonds held (position size)


def _cashflows(bond, ytm_override=None):
    """Generate (time, cashflow) pairs for a bond given a yield (for bump-and-reprice)."""
    ytm = bond.ytm if ytm_override is None else ytm_override
    n_periods = int(round(bond.years_to_maturity * bond.frequency))
    coupon = bond.face_value * bond.coupon_rate / bond.frequency
    times = np.arange(1, n_periods + 1) / bond.frequency
    cashflows = np.full(n_periods, coupon)
    cashflows[-1] += bond.face_value  # redemption at maturity
    return times, cashflows, ytm


def bond_price(bond, ytm_override=None):
    """Price a bond by discounting its cashflows at the (possibly bumped) YTM."""
    times, cashflows, ytm = _cashflows(bond, ytm_override)
    discount_factors = 1 / (1 + ytm / bond.frequency) ** (times * bond.frequency)
    return float(np.sum(cashflows * discount_factors))


def macaulay_duration(bond):
    """Macaulay Duration: cashflow-weighted average time to receipt, in years."""
    times, cashflows, ytm = _cashflows(bond)
    discount_factors = 1 / (1 + ytm / bond.frequency) ** (times * bond.frequency)
    pv_cashflows = cashflows * discount_factors
    price = pv_cashflows.sum()
    return float((times * pv_cashflows).sum() / price)


def modified_duration(bond):
    """Modified Duration = Macaulay Duration / (1 + ytm/frequency)."""
    mac_dur = macaulay_duration(bond)
    return mac_dur / (1 + bond.ytm / bond.frequency)


def dv01(bond, bump_bp=1.0):
    """
    DV01 via bump-and-reprice: reprice the bond with yield bumped up and down
    by `bump_bp` basis points, take the average absolute price change per bp.
    Reported as currency value per bond, per 1bp move.
    """
    bump = bump_bp / 10_000
    price_up = bond_price(bond, ytm_override=bond.ytm + bump)
    price_down = bond_price(bond, ytm_override=bond.ytm - bump)
    return (price_down - price_up) / 2  # positive DV01 = price falls when yields rise


def analyze_bond_portfolio(bonds):
    """
    Compute price, duration, modified duration, and DV01 for each bond in
    the portfolio, plus portfolio-level (quantity-weighted) totals.
    """
    rows = []
    total_market_value = 0.0
    total_dv01 = 0.0
    weighted_mod_dur_numerator = 0.0

    for b in bonds:
        price = bond_price(b)
        mac_dur = macaulay_duration(b)
        mod_dur = modified_duration(b)
        bond_dv01 = dv01(b)

        market_value = price * b.quantity
        position_dv01 = bond_dv01 * b.quantity

        rows.append({
            "name": b.name,
            "coupon_rate_pct": b.coupon_rate * 100,
            "years_to_maturity": b.years_to_maturity,
            "ytm_pct": b.ytm * 100,
            "price": round(price, 2),
            "quantity": b.quantity,
            "market_value": round(market_value, 2),
            "macaulay_duration_yrs": round(mac_dur, 3),
            "modified_duration_yrs": round(mod_dur, 3),
            "dv01_per_bond": round(bond_dv01, 4),
            "position_dv01": round(position_dv01, 2),
        })

        total_market_value += market_value
        total_dv01 += position_dv01
        weighted_mod_dur_numerator += mod_dur * market_value

    portfolio_modified_duration = weighted_mod_dur_numerator / total_market_value

    totals = {
        "total_market_value": round(total_market_value, 2),
        "portfolio_dv01": round(total_dv01, 2),
        "portfolio_modified_duration_yrs": round(portfolio_modified_duration, 3),
    }

    return pd.DataFrame(rows), totals


def rate_shock_pnl(bonds, shock_bp_list=(-100, -50, -25, 25, 50, 100)):
    """
    Full reprice (not duration-approximated) P&L of the bond portfolio under
    parallel yield curve shocks of the given sizes (in basis points).
    """
    base_prices = {b.name: bond_price(b) * b.quantity for b in bonds}
    base_total = sum(base_prices.values())

    rows = []
    for shock_bp in shock_bp_list:
        shock = shock_bp / 10_000
        shocked_total = sum(
            bond_price(b, ytm_override=b.ytm + shock) * b.quantity for b in bonds
        )
        pnl = shocked_total - base_total
        rows.append({
            "shock_bp": shock_bp,
            "portfolio_value": round(shocked_total, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / base_total * 100, 3),
        })
    return pd.DataFrame(rows)
