"""
black_scholes.py
-----------------
Black-Scholes-Merton pricing and Greeks for European call/put options,
plus portfolio-level aggregation across a book of positions.

Assumptions (standard Black-Scholes):
- European exercise only
- Constant volatility and risk-free rate over the option's life
- No dividends (a continuous dividend yield `q` is supported as an
  optional extension point, defaulted to 0)
- Lognormally distributed underlying price

Greeks reported are PER SHARE / PER UNIT OF UNDERLYING. Multiply by
quantity and contract multiplier to get position-level exposure.
"""

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, option_type="call", q=0.0):
    """Black-Scholes price of a European option."""
    if T <= 0:
        # At expiry, price is intrinsic value
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """
    Compute the standard Greeks for a single European option.

    Returns a dict with:
      price, delta, gamma, vega, theta, rho

    Units:
      delta - per $1 move in underlying (dimensionless, -1 to 1 for calls/puts)
      gamma - per $1 move in underlying, change in delta
      vega  - per 1.00 (100 percentage points) change in volatility; divide by
              100 for the more commonly quoted "per 1 vol point" convention
      theta - per YEAR of time decay; divide by 365 for "per day" convention
      rho   - per 1.00 (100 percentage points) change in interest rate; divide
              by 100 for "per 1% rate move" convention
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return {"price": intrinsic, "delta": float(S > K) if option_type == "call" else -float(S < K),
                "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf_d1 = norm.pdf(d1)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)

    price = bs_price(S, K, T, r, sigma, option_type, q)

    gamma = disc_q * pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * disc_q * pdf_d1 * np.sqrt(T)  # same for call & put

    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (-(S * disc_q * pdf_d1 * sigma) / (2 * np.sqrt(T))
                 - r * K * disc_r * norm.cdf(d2)
                 + q * S * disc_q * norm.cdf(d1))
        rho = K * T * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (-(S * disc_q * pdf_d1 * sigma) / (2 * np.sqrt(T))
                 + r * K * disc_r * norm.cdf(-d2)
                 - q * S * disc_q * norm.cdf(-d1))
        rho = -K * T * disc_r * norm.cdf(-d2)

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


@dataclass
class OptionPosition:
    """A single position in the options book."""
    name: str
    option_type: str   # "call" or "put"
    strike: float
    expiry_years: float
    quantity: int       # positive = long, negative = short
    multiplier: int = 100  # standard equity option contract multiplier


def price_book(positions, S, r, sigma, q=0.0):
    """
    Compute price and Greeks for every position in the book, plus the
    portfolio-level (quantity- and multiplier-weighted) totals.

    Returns (per_position_df, portfolio_totals_dict)
    """
    import pandas as pd

    rows = []
    totals = {"price": 0.0, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

    for pos in positions:
        g = bs_greeks(S, pos.strike, pos.expiry_years, r, sigma, pos.option_type, q)
        exposure_factor = pos.quantity * pos.multiplier

        row = {
            "name": pos.name,
            "type": pos.option_type,
            "strike": pos.strike,
            "expiry_years": pos.expiry_years,
            "quantity": pos.quantity,
            "price_per_unit": g["price"],
            "delta_per_unit": g["delta"],
            "position_value": g["price"] * exposure_factor,
            "position_delta": g["delta"] * exposure_factor,
            "position_gamma": g["gamma"] * exposure_factor,
            "position_vega": g["vega"] * exposure_factor / 100,   # per 1 vol point
            "position_theta": g["theta"] * exposure_factor / 365,  # per day
            "position_rho": g["rho"] * exposure_factor / 100,      # per 1% rate move
        }
        rows.append(row)

        totals["price"] += row["position_value"]
        totals["delta"] += row["position_delta"]
        totals["gamma"] += row["position_gamma"]
        totals["vega"] += row["position_vega"]
        totals["theta"] += row["position_theta"]
        totals["rho"] += row["position_rho"]

    return pd.DataFrame(rows), totals
