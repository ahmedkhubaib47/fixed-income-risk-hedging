"""Refresh the cached FRED Treasury par-yield snapshot in ``data/``.

Downloads the latest complete set of Treasury constant-maturity yields
(DGS3MO ... DGS30) from FRED and caches it with provenance (source,
series, observation and retrieval dates) at
``data/fred_treasury_yields.csv``.  The analysis scripts read the cache,
so results are reproducible against a stated market snapshot; run this
script explicitly when a newer snapshot is wanted.

Run from the repository root:
    python scripts/fetch_fred_curve.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income.market_data import load_treasury_yields  # noqa: E402


def main() -> None:
    snapshot = load_treasury_yields(refresh=True)
    print(json.dumps(snapshot.provenance(), indent=2))
    if snapshot.is_fallback:
        print(
            "WARNING: FRED unreachable and no cache existed; the labelled "
            "fallback snapshot is in use and nothing was cached."
        )


if __name__ == "__main__":
    main()
