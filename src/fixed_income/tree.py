"""Binomial short-rate tree (Black-Derman-Toy style) and callable bonds.

A recombining binomial tree for the one-period short rate is calibrated
to the input zero curve so that the tree reprices every zero-coupon
bond on that curve; embedded options are then priced by backward
induction with the issuer's call decision at each call date.  This is
the standard arbitrage-free framework for callable bonds: the straight
bond is worth the same on the tree as on the curve (a calibration
identity the tests check), and the callable bond is worth less by the
value of the issuer's option.

Model specification (stated assumptions)
----------------------------------------
* Time steps of ``dt = 0.5`` years, aligned with semiannual coupons.
* Lognormal short rates in the Black-Derman-Toy form
  ``r(i, j) = a_i * exp(sigma * sqrt(dt) * (2j - i))`` for node
  ``(i, j)``, ``j = 0..i`` counting up-moves, with constant relative
  volatility ``sigma`` (default 12% per annum -- an assumption, stated
  wherever results are reported; sensitivity to it is part of the
  analysis).  Lognormality keeps rates positive.
* Risk-neutral up/down probabilities of 1/2; one-period discounting at
  the simple short rate, ``1 / (1 + r * dt)``.
* Calibration: the level ``a_i`` at each step is solved sequentially so
  that the tree price of a zero-coupon bond maturing at step ``i + 1``
  equals the curve discount factor.  Arrow-Debreu state prices are
  propagated forward to make each step's solve one-dimensional.

Callable bond convention: value at a node is ex-coupon.  At a call date
the issuer redeems at the call price (plus the coupon then due, which
is paid either way) whenever the continuation value exceeds it, so the
holder's value is ``min(continuation, call_price)``.  Calls are
Bermuda-style: every coupon date from the first call date to maturity.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .curve import YieldCurve


class ShortRateTree:
    """BDT-style binomial tree calibrated to a zero curve."""

    def __init__(
        self,
        curve: YieldCurve,
        years: float,
        dt: float = 0.5,
        sigma: float = 0.12,
    ):
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        steps = int(round(years / dt))
        if steps < 1 or abs(steps * dt - years) > 1e-9:
            raise ValueError("years must be a whole number of dt steps")
        self.curve = curve
        self.dt = float(dt)
        self.sigma = float(sigma)
        self.steps = steps
        self.levels: list[float] = []  # calibrated a_i per step
        self._calibrate()

    # ------------------------------------------------------------------
    def short_rates(self, i: int) -> np.ndarray:
        """Short rates at step ``i`` for nodes j = 0..i (low to high)."""
        j = np.arange(i + 1)
        return self.levels[i] * np.exp(
            self.sigma * np.sqrt(self.dt) * (2 * j - i)
        )

    def _calibrate(self) -> None:
        # Arrow-Debreu state prices Q(i, j): value today of 1 paid in
        # state (i, j).  Q(0, 0) = 1; propagate with the calibrated
        # rates.  At step i, choose a_i so that discounting one more
        # period reproduces the curve DF at t_{i+1}:
        #   sum_j Q(i, j) / (1 + r(i, j) dt) = DF(t_{i+1}).
        state_prices = np.array([1.0])
        spread = self.sigma * np.sqrt(self.dt)
        for i in range(self.steps):
            j = np.arange(i + 1)
            shape = np.exp(spread * (2 * j - i))
            target_df = self.curve.discount_factor((i + 1) * self.dt)

            def error(log_a: float, shape=shape, q=state_prices, target=target_df):
                rates = np.exp(log_a) * shape
                return float(np.sum(q / (1.0 + rates * self.dt))) - target

            # Tree DF falls as the level rises; bracket widely in log space.
            log_a = brentq(error, -12.0, 2.0, xtol=1e-13)
            self.levels.append(float(np.exp(log_a)))
            discount = 1.0 / (1.0 + self.short_rates(i) * self.dt)
            next_q = np.zeros(i + 2)
            contribution = 0.5 * state_prices * discount
            next_q[:-1] += contribution  # down move: j unchanged
            next_q[1:] += contribution  # up move: j + 1
            state_prices = next_q
        self._terminal_state_prices = state_prices

    # ------------------------------------------------------------------
    def zero_bond_price(self, maturity_years: float, face: float = 100.0) -> float:
        """Tree price of a zero-coupon bond; equals curve DF x face if
        the maturity is on the step grid (calibration identity)."""
        steps = int(round(maturity_years / self.dt))
        if steps > self.steps:
            raise ValueError("maturity beyond tree horizon")
        values = np.full(steps + 1, float(face))
        for i in range(steps - 1, -1, -1):
            discount = 1.0 / (1.0 + self.short_rates(i) * self.dt)
            values = discount * 0.5 * (values[:-1] + values[1:])
        return float(values[0])

    def calibration_errors(self) -> list[dict]:
        """Tree-vs-curve zero-bond pricing error at every step maturity."""
        rows = []
        for i in range(1, self.steps + 1):
            t = i * self.dt
            rows.append(
                {
                    "maturity_years": t,
                    "curve_discount_factor": self.curve.discount_factor(t),
                    "tree_discount_factor": self.zero_bond_price(t, face=1.0),
                    "error": self.zero_bond_price(t, face=1.0)
                    - self.curve.discount_factor(t),
                }
            )
        return rows


def _bond_values_on_tree(
    tree: ShortRateTree,
    face: float,
    coupon_rate: float,
    maturity_years: float,
    call_price: float | None = None,
    first_call_years: float | None = None,
) -> float:
    """Backward induction for a semiannual-coupon bond on the tree.

    Values are ex-coupon.  At maturity the ex-coupon value is the face;
    stepping back adds the coupon due at the next date.  On call dates
    (every coupon date from ``first_call_years``) the ex-coupon value
    is capped at ``call_price``.
    """
    dt = tree.dt
    steps = int(round(maturity_years / dt))
    if steps > tree.steps:
        raise ValueError("bond maturity beyond tree horizon")
    coupon = face * coupon_rate * dt  # dt = 1/freq for semiannual grid
    values = np.full(steps + 1, float(face))  # ex-coupon at maturity
    for i in range(steps - 1, -1, -1):
        discount = 1.0 / (1.0 + tree.short_rates(i) * dt)
        values = discount * 0.5 * ((values[:-1] + coupon) + (values[1:] + coupon))
        t = i * dt
        if (
            call_price is not None
            and first_call_years is not None
            and t >= first_call_years - 1e-12
            and i > 0
        ):
            values = np.minimum(values, call_price)
    return float(values[0])


class CallableBond:
    """Fixed-coupon bond callable at par (or a stated price) by the issuer.

    Priced on a :class:`ShortRateTree` calibrated to the valuation
    curve.  The straight (non-callable) value, the embedded option
    value and effective duration/convexity (from recalibrating the tree
    to parallel-shifted curves) are all reported, because the
    economically interesting behaviour -- price compression and
    negative convexity as yields fall toward the call -- only appears
    when the option is repriced, not from cash-flow formulas.
    """

    def __init__(
        self,
        face: float,
        coupon_rate: float,
        maturity: float,
        first_call_years: float,
        call_price: float | None = None,
        sigma: float = 0.12,
        dt: float = 0.5,
    ):
        if face <= 0 or maturity <= 0:
            raise ValueError("face and maturity must be positive")
        if not (0 < first_call_years < maturity):
            raise ValueError("first call must fall inside the bond's life")
        self.face = float(face)
        self.coupon_rate = float(coupon_rate)
        self.maturity = float(maturity)
        self.first_call_years = float(first_call_years)
        self.call_price = float(face if call_price is None else call_price)
        self.sigma = float(sigma)
        self.dt = float(dt)

    def _tree(self, curve: YieldCurve) -> ShortRateTree:
        return ShortRateTree(curve, self.maturity, dt=self.dt, sigma=self.sigma)

    def straight_price(self, curve: YieldCurve) -> float:
        """Value ignoring the call, on the calibrated tree."""
        return _bond_values_on_tree(
            self._tree(curve), self.face, self.coupon_rate, self.maturity
        )

    def price(self, curve: YieldCurve) -> float:
        """Callable value on the calibrated tree."""
        return _bond_values_on_tree(
            self._tree(curve),
            self.face,
            self.coupon_rate,
            self.maturity,
            call_price=self.call_price,
            first_call_years=self.first_call_years,
        )

    def option_value(self, curve: YieldCurve) -> float:
        """Value of the issuer's call option: straight minus callable."""
        tree = self._tree(curve)
        straight = _bond_values_on_tree(
            tree, self.face, self.coupon_rate, self.maturity
        )
        callable_ = _bond_values_on_tree(
            tree,
            self.face,
            self.coupon_rate,
            self.maturity,
            call_price=self.call_price,
            first_call_years=self.first_call_years,
        )
        return straight - callable_

    def summary(self, curve: YieldCurve, bump: float = 0.0025) -> dict:
        """Prices, option value and effective risk measures.

        Effective duration/convexity reprice on trees recalibrated to
        curves shifted by +/-``bump`` (default 25bp), for both the
        callable bond and its straight counterpart, so the negative
        convexity induced by the call is directly comparable.
        """
        from .risk import effective_convexity, effective_duration

        straight = self.straight_price(curve)
        callable_ = self.price(curve)
        return {
            "face": self.face,
            "coupon_rate": self.coupon_rate,
            "maturity_years": self.maturity,
            "first_call_years": self.first_call_years,
            "call_price": self.call_price,
            "sigma": self.sigma,
            "straight_price": straight,
            "callable_price": callable_,
            "option_value": straight - callable_,
            "option_value_pct_of_face": 100.0 * (straight - callable_) / self.face,
            "straight_effective_duration": effective_duration(
                self.straight_price, curve, bump
            ),
            "callable_effective_duration": effective_duration(
                self.price, curve, bump
            ),
            "straight_effective_convexity": effective_convexity(
                self.straight_price, curve, bump
            ),
            "callable_effective_convexity": effective_convexity(
                self.price, curve, bump
            ),
        }
