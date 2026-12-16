"""Bootstrapping a zero curve from Treasury par yields.

Constant-maturity Treasury yields are *par* yields: the coupon rate at
which a bond of that maturity prices at par.  Discounting cash flows
requires zero rates, so the par curve is bootstrapped node by node.

Method
------
* Each node tenor ``T`` defines a hypothetical semiannual-coupon par
  bond (coupon = par yield, face 100) that must reprice to exactly 100.
  Maturities under six months are treated as single-cash-flow
  instruments (coupon plus principal at maturity), consistent with
  bill-style quotation to a first approximation.
* Nodes are solved sequentially from shortest to longest.  When solving
  node ``k``, zero rates at earlier nodes are already fixed; the
  unknown is the zero rate at ``T_k``.  Coupon dates between nodes get
  zero rates by **linear interpolation on annually-compounded zero
  rates** (the same interpolation :class:`InterpolatedCurve` applies
  afterwards, so the bootstrap is internally consistent), with flat
  extrapolation beyond the last solved node while solving.
* Each node rate is found by bisection/Brent root-finding on the par
  bond's pricing error, which is monotone decreasing in the node rate.

The result is an :class:`InterpolatedCurve` of annually-compounded zero
rates plus diagnostics: the repricing error of every input par bond
(should be ~1e-10) and the par-vs-zero spread at each node.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .curve import InterpolatedCurve


def _par_bond_cashflows(tenor: float, par_yield: float, freq: int = 2):
    """(times, amounts) of a face-100 par bond at the given tenor."""
    if tenor < 1.0 / freq:
        return np.array([tenor]), np.array([100.0 * (1.0 + par_yield * tenor)])
    n = int(round(tenor * freq))
    times = np.arange(1, n + 1) / freq
    amounts = np.full(n, 100.0 * par_yield / freq)
    amounts[-1] += 100.0
    return times, amounts


def bootstrap_zero_curve(tenors, par_yields, freq: int = 2):
    """Bootstrap annually-compounded zero rates from par yields.

    Parameters
    ----------
    tenors : sequence of float
        Node maturities in years, strictly increasing.
    par_yields : sequence of float
        Par yields as decimals (0.0486 = 4.86%), semiannual compounding.

    Returns
    -------
    (curve, diagnostics)
        ``curve`` is an :class:`InterpolatedCurve`; ``diagnostics`` is a
        list of per-node dicts with tenor, par yield, bootstrapped zero
        rate, discount factor and par-bond repricing error.
    """
    tenors = np.asarray(tenors, dtype=float)
    par_yields = np.asarray(par_yields, dtype=float)
    if tenors.ndim != 1 or len(tenors) != len(par_yields) or len(tenors) < 2:
        raise ValueError("tenors and par_yields must be equal-length 1-D arrays")
    if np.any(np.diff(tenors) <= 0):
        raise ValueError("tenors must be strictly increasing")
    if np.any(par_yields <= -0.5):
        raise ValueError("par yields implausibly negative")

    zero_rates: list[float] = []

    def discount_factors(times, trial_rate, node_index):
        """DFs with nodes < node_index fixed, node_index at trial_rate.

        Zero rates are linearly interpolated between solved nodes (and
        the trial node); beyond the trial node the trial rate is held
        flat, which is all the current par bond needs since its last
        cash flow is at the node tenor itself.
        """
        node_tenors = tenors[: node_index + 1]
        node_rates = np.array(zero_rates + [trial_rate])
        rates = np.interp(times, node_tenors, node_rates)
        return (1.0 + rates) ** -times

    for k, (tenor, par_yield) in enumerate(zip(tenors, par_yields)):
        times, amounts = _par_bond_cashflows(tenor, par_yield, freq)

        def pricing_error(trial_rate, times=times, amounts=amounts, k=k):
            return float(np.sum(amounts * discount_factors(times, trial_rate, k))) - 100.0

        lo, hi = -0.02, 0.30
        if pricing_error(lo) < 0 or pricing_error(hi) > 0:
            raise ValueError(f"cannot bracket zero rate at tenor {tenor}")
        zero_rates.append(brentq(pricing_error, lo, hi, xtol=1e-14))

    curve = InterpolatedCurve(tenors=tenors, rates=np.array(zero_rates))
    diagnostics = []
    for tenor, par_yield, zero_rate in zip(tenors, par_yields, zero_rates):
        times, amounts = _par_bond_cashflows(tenor, par_yield, freq)
        repriced = float(np.sum(amounts * curve.discount_factors(times)))
        diagnostics.append(
            {
                "tenor_years": float(tenor),
                "par_yield": float(par_yield),
                "zero_rate": float(zero_rate),
                "discount_factor": curve.discount_factor(float(tenor)),
                "par_bond_repricing_error": repriced - 100.0,
            }
        )
    return curve, diagnostics
