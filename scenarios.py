"""
scenarios.py
------------
User-defined market shock scenarios applied jointly to the options book
(spot / vol shocks) and the bond portfolio (rate shocks), so the dashboard
can answer: "what happens to my combined risk book if the market moves by X?"
"""

import numpy as np
import pandas as pd

from options.black_scholes import price_book
from bonds.bond_risk import analyze_bond_portfolio


def combined_scenario_pnl(option_positions, bond_positions, base_S, base_r, base_sigma,
                           spot_shocks_pct=(-10, -5, 0, 5, 10),
                           vol_shocks_pct=(0,),
                           rate_shocks_bp=(0,)):
    """
    Grid of combined scenarios across spot, vol, and rate shocks. For each
    combination, reprices both the options book and bond portfolio and
    reports total P&L.
    """
    _, base_opt_totals = price_book(option_positions, base_S, base_r, base_sigma)
    _, base_bond_totals = analyze_bond_portfolio(bond_positions)
    base_total_value = base_opt_totals["price"] + base_bond_totals["total_market_value"]

    rows = []
    for spot_pct in spot_shocks_pct:
        for vol_pct in vol_shocks_pct:
            for rate_bp in rate_shocks_bp:
                shocked_S = base_S * (1 + spot_pct / 100)
                shocked_sigma = max(base_sigma + vol_pct / 100, 0.001)
                shocked_r = base_r + rate_bp / 10_000

                _, opt_totals = price_book(option_positions, shocked_S, shocked_r, shocked_sigma)

                # apply the same rate shock to the bond book
                bumped_bonds = []
                for b in bond_positions:
                    bumped = type(b)(**{**b.__dict__, "ytm": b.ytm + rate_bp / 10_000})
                    bumped_bonds.append(bumped)
                _, bond_totals = analyze_bond_portfolio(bumped_bonds)

                shocked_total_value = opt_totals["price"] + bond_totals["total_market_value"]
                pnl = shocked_total_value - base_total_value

                rows.append({
                    "spot_shock_pct": spot_pct,
                    "vol_shock_pct": vol_pct,
                    "rate_shock_bp": rate_bp,
                    "options_value": round(opt_totals["price"], 2),
                    "bonds_value": round(bond_totals["total_market_value"], 2),
                    "total_value": round(shocked_total_value, 2),
                    "total_pnl": round(pnl, 2),
                })

    return pd.DataFrame(rows), base_total_value
