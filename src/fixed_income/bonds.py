"""Bond instruments and interest-rate risk measures.

Every instrument exposes its contractual (or, for floaters, curve-implied)
cash flows, from which price, Macaulay duration, modified duration, dollar
duration (DV01) and convexity are computed in one consistent place.

Conventions
-----------
* Face values are in currency units; prices are dirty prices in the same
  units (settlement is assumed to fall on a coupon date, so there is no
  accrued interest to separate).
* Coupon frequency ``freq`` is payments per year (2 = semiannual).
* Yield to maturity is quoted with the same compounding frequency as the
  coupon payments.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .curve import FlatCurve, YieldCurve


class Bond:
    """Base class: cash-flow schedule plus generic risk measures."""

    def __init__(self, face: float, maturity: float, freq: int = 2):
        if face <= 0:
            raise ValueError("face must be positive")
        if maturity <= 0:
            raise ValueError("maturity must be positive")
        if freq < 1:
            raise ValueError("freq must be at least 1")
        self.face = float(face)
        self.maturity = float(maturity)
        self.freq = int(freq)

    # ------------------------------------------------------------------
    # Cash flows
    # ------------------------------------------------------------------
    def payment_times(self) -> np.ndarray:
        """Coupon/payment dates in years from settlement."""
        n = int(round(self.maturity * self.freq))
        if n < 1:
            raise ValueError("maturity shorter than one coupon period")
        return np.arange(1, n + 1) / self.freq

    def cashflows(self, curve: YieldCurve | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(times, amounts)`` for this bond.

        ``curve`` is required for instruments whose coupons depend on
        reference rates (floaters and inverse floaters); it is ignored for
        fixed cash-flow bonds.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Pricing
    # ------------------------------------------------------------------
    def price(self, curve: YieldCurve) -> float:
        """Dirty price obtained by discounting cash flows on ``curve``."""
        times, amounts = self.cashflows(curve)
        return float(np.sum(amounts * curve.discount_factors(times)))

    def price_at_yield(self, ytm: float) -> float:
        """Price at a flat yield to maturity (compounded ``freq`` times)."""
        times, amounts = self.cashflows(FlatCurve(ytm))
        discount = (1.0 + ytm / self.freq) ** (-self.freq * times)
        return float(np.sum(amounts * discount))

    def yield_to_maturity(self, price: float) -> float:
        """Yield to maturity implied by ``price`` (root-finding)."""
        if price <= 0:
            raise ValueError("price must be positive")

        def gap(ytm: float) -> float:
            return self.price_at_yield(ytm) - price

        # Bracket generously: -50% to +200% annual yield.
        return float(brentq(gap, -0.5, 2.0, xtol=1e-12))

    # ------------------------------------------------------------------
    # Risk measures
    # ------------------------------------------------------------------
    def macaulay_duration(self, curve: YieldCurve) -> float:
        """Present-value-weighted average time to receipt, in years."""
        times, amounts = self.cashflows(curve)
        pv = amounts * curve.discount_factors(times)
        return float(np.sum(times * pv) / np.sum(pv))

    def modified_duration(self, curve: YieldCurve) -> float:
        """Percentage price sensitivity to a parallel yield shift.

        Computed by symmetric repricing under +/-1bp parallel shifts of the
        whole curve, which keeps the measure consistent for floaters whose
        coupons move with reference rates (a cash-flow formula would treat
        floater coupons as fixed and overstate duration).
        """
        bump = 1e-4
        up = self.price(curve.shifted(+bump))
        down = self.price(curve.shifted(-bump))
        base = self.price(curve)
        return float(-(up - down) / (2.0 * bump * base))

    def dollar_duration(self, curve: YieldCurve) -> float:
        """DV01: currency change in value for a +1bp parallel shift.

        Signed so that a long position in a normal bond has positive DV01
        meaning "loses this amount when yields rise 1bp" is reported as a
        positive exposure number; see :meth:`dv01`.
        """
        return self.modified_duration(curve) * self.price(curve) * 1e-4

    def dv01(self, curve: YieldCurve) -> float:
        """Alias for :meth:`dollar_duration` (value change per +1bp, signed
        as exposure: positive for a typical long bond)."""
        return self.dollar_duration(curve)

    def convexity(self, curve: YieldCurve) -> float:
        """Convexity from symmetric repricing under +/-10bp shifts."""
        bump = 1e-3
        up = self.price(curve.shifted(+bump))
        down = self.price(curve.shifted(-bump))
        base = self.price(curve)
        return float((up + down - 2.0 * base) / (base * bump**2))

    def summary(self, curve: YieldCurve) -> dict:
        """Key valuation and risk figures as a dictionary."""
        price = self.price(curve)
        return {
            "instrument": type(self).__name__,
            "face": self.face,
            "maturity_years": self.maturity,
            "price": price,
            "price_pct_of_face": 100.0 * price / self.face,
            "macaulay_duration": self.macaulay_duration(curve),
            "modified_duration": self.modified_duration(curve),
            "dv01": self.dv01(curve),
            "convexity": self.convexity(curve),
        }


class FixedCouponBond(Bond):
    """Standard fixed-rate coupon bond."""

    def __init__(self, face: float, coupon_rate: float, maturity: float, freq: int = 2):
        super().__init__(face, maturity, freq)
        if coupon_rate < 0:
            raise ValueError("coupon_rate must be non-negative")
        self.coupon_rate = float(coupon_rate)

    def cashflows(self, curve: YieldCurve | None = None):
        times = self.payment_times()
        amounts = np.full(len(times), self.face * self.coupon_rate / self.freq)
        amounts[-1] += self.face
        return times, amounts


class ZeroCouponBond(Bond):
    """Zero-coupon bond: a single payment of face at maturity."""

    def __init__(self, face: float, maturity: float):
        super().__init__(face, maturity, freq=1)

    def cashflows(self, curve: YieldCurve | None = None):
        return np.array([self.maturity]), np.array([self.face])


class FloatingRateBond(Bond):
    """Floating-rate note resetting to the curve-implied forward rate.

    Coupon for each period is ``(forward + spread) * face / freq`` where the
    forward is derived from the valuation curve (single-curve framework).
    Valued on a reset date with zero spread, the note prices at par for any
    curve shape -- the standard sanity check exercised in the tests.
    """

    def __init__(self, face: float, maturity: float, freq: int = 2, spread: float = 0.0):
        super().__init__(face, maturity, freq)
        self.spread = float(spread)

    def cashflows(self, curve: YieldCurve | None = None):
        if curve is None:
            raise ValueError("FloatingRateBond.cashflows requires a curve")
        times = self.payment_times()
        starts = np.concatenate([[0.0], times[:-1]])
        forwards = np.array(
            [curve.forward_rate(s, e) for s, e in zip(starts, times)]
        )
        amounts = self.face * (forwards + self.spread) / self.freq
        amounts[-1] += self.face
        return times, amounts


class InverseFloater(Bond):
    """Inverse floater: coupon falls as reference rates rise.

    Coupon rate per period is
    ``max(fixed_leg - leverage * forward_rate, floor)``. With leverage
    above one the instrument concentrates interest-rate risk: its duration
    can be several times that of a fixed-rate bond of the same maturity,
    which is precisely why leveraged holders of inverse floaters (the
    Orange County pool being the canonical example) suffered outsized
    losses when rates rose.
    """

    def __init__(
        self,
        face: float,
        maturity: float,
        fixed_leg: float,
        leverage: float = 1.0,
        freq: int = 2,
        floor: float = 0.0,
    ):
        super().__init__(face, maturity, freq)
        if leverage < 0:
            raise ValueError("leverage must be non-negative")
        self.fixed_leg = float(fixed_leg)
        self.leverage = float(leverage)
        self.floor = float(floor)

    def cashflows(self, curve: YieldCurve | None = None):
        if curve is None:
            raise ValueError("InverseFloater.cashflows requires a curve")
        times = self.payment_times()
        starts = np.concatenate([[0.0], times[:-1]])
        forwards = np.array(
            [curve.forward_rate(s, e) for s, e in zip(starts, times)]
        )
        coupon_rates = np.maximum(self.fixed_leg - self.leverage * forwards, self.floor)
        amounts = self.face * coupon_rates / self.freq
        amounts[-1] += self.face
        return times, amounts
