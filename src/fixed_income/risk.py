"""Effective and key-rate interest-rate risk measures.

Modified duration summarises exposure to a *parallel* curve shift.
Key-rate durations decompose that exposure by curve segment: the shift
applied for node ``k`` is a tent (triangular) function peaked at the
node tenor, decaying linearly to zero at the neighbouring nodes, and
held flat beyond the first/last node.  The tent functions form a
partition of unity -- at every tenor they sum to exactly one -- so the
key-rate durations sum (up to repricing nonlinearity) to the modified
duration, which the tests verify.  That identity is what makes the
profile an honest decomposition rather than a separate, inconsistent
set of numbers.

All measures here are *effective*: they reprice the instrument or
portfolio in full under bumped curves, so coupon resets on floaters,
coupon floors on inverse floaters and call features (via a repricing
callback) are all captured.  Nothing is computed from a fixed-cash-flow
formula.
"""

from __future__ import annotations

import numpy as np

from .curve import YieldCurve

#: Default key-rate nodes (years) spanning the Treasury curve.
DEFAULT_KEY_RATE_NODES = (0.5, 2.0, 5.0, 10.0, 20.0, 30.0)


def tent_shift_fn(nodes, node_index: int, bump: float):
    """Tenor-dependent shift for one key-rate node.

    Returns a function ``shift(t)`` equal to ``bump`` at
    ``nodes[node_index]``, decaying linearly to zero at the adjacent
    nodes, and flat at ``bump`` beyond the outermost node on its side
    (so the family of tents sums to ``bump`` at every tenor).
    """
    nodes = np.asarray(nodes, dtype=float)
    if np.any(np.diff(nodes) <= 0):
        raise ValueError("key-rate nodes must be strictly increasing")
    weights = np.zeros(len(nodes))
    weights[node_index] = 1.0

    def shift(t: float) -> float:
        return float(bump * np.interp(t, nodes, weights))

    return shift


def effective_duration(price_fn, curve: YieldCurve, bump: float = 0.0025) -> float:
    """Effective duration from symmetric repricing.

    ``price_fn(curve) -> price`` is any repricing callback (a bond, a
    portfolio, or a tree-priced callable recalibrated to the bumped
    curve).  The default +/-25bp bump is wide enough to expose the
    price compression of callable bonds while remaining local.
    """
    base = price_fn(curve)
    up = price_fn(curve.shifted(+bump))
    down = price_fn(curve.shifted(-bump))
    return float(-(up - down) / (2.0 * bump * base))


def effective_convexity(price_fn, curve: YieldCurve, bump: float = 0.0025) -> float:
    """Effective convexity from symmetric repricing (see above)."""
    base = price_fn(curve)
    up = price_fn(curve.shifted(+bump))
    down = price_fn(curve.shifted(-bump))
    return float((up + down - 2.0 * base) / (base * bump**2))


def key_rate_durations(price_fn, curve: YieldCurve, nodes=DEFAULT_KEY_RATE_NODES,
                       bump: float = 1e-4) -> list[dict]:
    """Key-rate duration and DV01 profile of a repricing callback.

    Each node is bumped by +/-``bump`` through its tent function and
    the position repriced in full.  Returns one dict per node with
    ``node_years``, ``key_rate_duration`` (years) and ``key_rate_dv01``
    (currency loss per +1bp move of that node alone; signed as
    exposure, matching :meth:`Bond.dv01`).
    """
    base = price_fn(curve)
    rows = []
    for k, node in enumerate(nodes):
        up = price_fn(curve.twisted(tent_shift_fn(nodes, k, +bump)))
        down = price_fn(curve.twisted(tent_shift_fn(nodes, k, -bump)))
        krd = -(up - down) / (2.0 * bump * base)
        rows.append(
            {
                "node_years": float(node),
                "key_rate_duration": float(krd),
                "key_rate_dv01": float(krd * base * 1e-4),
            }
        )
    return rows


def key_rate_dv01_vector(price_fn, curve: YieldCurve,
                         nodes=DEFAULT_KEY_RATE_NODES) -> np.ndarray:
    """Key-rate DV01s as a vector, for hedge-ratio linear algebra."""
    return np.array(
        [row["key_rate_dv01"] for row in key_rate_durations(price_fn, curve, nodes)]
    )
