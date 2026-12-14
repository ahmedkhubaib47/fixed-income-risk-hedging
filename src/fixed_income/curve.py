"""Yield curve representations used for discounting bond cash flows.

Two curve types are provided:

* :class:`FlatCurve` -- a single annually-compounded zero rate for all
  maturities. Useful for closed-form checks and scenario work.
* :class:`InterpolatedCurve` -- zero rates observed at a set of tenors,
  linearly interpolated between points and held flat outside the range.

All rates are decimals (0.04 means 4%) and all times are in years.
Discount factors use annual compounding: ``DF(t) = (1 + r(t)) ** -t``.
"""

from __future__ import annotations

import numpy as np


class YieldCurve:
    """Base class defining the discounting interface."""

    def zero_rate(self, t: float) -> float:
        """Annually-compounded zero rate for maturity ``t`` years."""
        raise NotImplementedError

    def discount_factor(self, t: float) -> float:
        """Present value of one unit of currency paid at time ``t``."""
        if t < 0:
            raise ValueError("maturity t must be non-negative")
        if t == 0:
            return 1.0
        return float((1.0 + self.zero_rate(t)) ** -t)

    def discount_factors(self, times: np.ndarray) -> np.ndarray:
        """Vectorised discount factors for an array of payment times."""
        times = np.asarray(times, dtype=float)
        rates = np.array([self.zero_rate(t) for t in times])
        return (1.0 + rates) ** -times

    def forward_rate(self, t_start: float, t_end: float) -> float:
        """Simple forward rate between ``t_start`` and ``t_end``.

        Defined so that discounting from ``t_end`` to ``t_start`` at this
        rate reproduces the ratio of discount factors. This is the rate a
        floating-rate note resetting at ``t_start`` would reference in a
        single-curve framework.
        """
        if t_end <= t_start:
            raise ValueError("t_end must exceed t_start")
        df_start = self.discount_factor(t_start)
        df_end = self.discount_factor(t_end)
        return float((df_start / df_end - 1.0) / (t_end - t_start))

    def shifted(self, shift: float) -> "YieldCurve":
        """Return a curve with every zero rate moved by ``shift`` (decimal)."""
        return _ShiftedCurve(self, lambda t: shift)

    def twisted(self, shift_fn) -> "YieldCurve":
        """Return a curve with tenor-dependent shifts ``shift_fn(t)``."""
        return _ShiftedCurve(self, shift_fn)


class FlatCurve(YieldCurve):
    """A flat yield curve at a single annually-compounded rate."""

    def __init__(self, rate: float):
        if rate <= -1.0:
            raise ValueError("rate must exceed -100%")
        self.rate = float(rate)

    def zero_rate(self, t: float) -> float:
        return self.rate

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"FlatCurve(rate={self.rate:.4%})"


class InterpolatedCurve(YieldCurve):
    """Zero curve built from observed tenor/rate points.

    Rates between observed tenors are linearly interpolated; outside the
    observed range the nearest rate is held constant.
    """

    def __init__(self, tenors, rates):
        tenors = np.asarray(tenors, dtype=float)
        rates = np.asarray(rates, dtype=float)
        if tenors.ndim != 1 or rates.ndim != 1 or len(tenors) != len(rates):
            raise ValueError("tenors and rates must be equal-length 1-D arrays")
        if len(tenors) < 2:
            raise ValueError("at least two tenor points are required")
        if np.any(np.diff(tenors) <= 0):
            raise ValueError("tenors must be strictly increasing")
        if np.any(rates <= -1.0):
            raise ValueError("rates must exceed -100%")
        self.tenors = tenors
        self.rates = rates

    def zero_rate(self, t: float) -> float:
        return float(np.interp(t, self.tenors, self.rates))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        pts = ", ".join(f"{t:g}y:{r:.2%}" for t, r in zip(self.tenors, self.rates))
        return f"InterpolatedCurve({pts})"


class _ShiftedCurve(YieldCurve):
    """Wrapper applying a tenor-dependent shift to a base curve."""

    def __init__(self, base: YieldCurve, shift_fn):
        self.base = base
        self.shift_fn = shift_fn

    def zero_rate(self, t: float) -> float:
        return self.base.zero_rate(t) + float(self.shift_fn(t))
