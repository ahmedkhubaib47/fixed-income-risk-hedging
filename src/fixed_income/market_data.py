"""Treasury constant-maturity yields from FRED, with a local cache.

The real-curve analysis in this repository is calibrated to the U.S.
Treasury par yield curve as published by the Federal Reserve Bank of
St. Louis (FRED) "Market Yield on U.S. Treasury Securities at ...
Constant Maturity" series.  Yields are downloaded from FRED's public
``fredgraph.csv`` endpoint (no API key required), cached under ``data/``
together with a provenance record, and only then used for bootstrapping.

Provenance discipline
---------------------
* A cached file records the source URL pattern, the series identifiers,
  the observation date of the yields actually used, and the retrieval
  date.  Results derived from it can therefore be traced to a stated
  market snapshot.
* If the download fails and no cache exists, :func:`load_treasury_yields`
  returns :data:`FALLBACK_SNAPSHOT`, a small set of round, illustrative
  yields that is explicitly labelled as a fallback.  It carries **no**
  observation date, because it is not a market observation; downstream
  code must surface the ``is_fallback`` flag wherever the yields are
  reported so fallback numbers are never presented as real data.
"""

from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta

#: FRED series id -> tenor in years for the Treasury constant-maturity
#: par yields used to build the curve.
FRED_TREASURY_SERIES: dict[str, float] = {
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

DEFAULT_CACHE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "fred_treasury_yields.csv"
)


@dataclass
class TreasuryYieldSnapshot:
    """One day's Treasury par yields plus where they came from.

    ``yields_pct`` maps tenor (years) to par yield in percent
    (e.g. ``10.0 -> 4.86``).  ``observation_date`` is ``None`` only for
    the labelled fallback snapshot.
    """

    yields_pct: dict[float, float]
    observation_date: str | None
    retrieval_date: str | None
    source: str
    series: dict[str, float] = field(default_factory=lambda: dict(FRED_TREASURY_SERIES))
    is_fallback: bool = False

    @property
    def tenors(self) -> list[float]:
        return sorted(self.yields_pct)

    @property
    def par_yields(self) -> list[float]:
        """Par yields as decimals, ordered by tenor."""
        return [self.yields_pct[t] / 100.0 for t in self.tenors]

    def provenance(self) -> dict:
        return {
            "source": self.source,
            "series": {sid: tenor for sid, tenor in self.series.items()},
            "observation_date": self.observation_date,
            "retrieval_date": self.retrieval_date,
            "is_fallback": self.is_fallback,
            "yields_pct_by_tenor_years": {
                str(t): self.yields_pct[t] for t in self.tenors
            },
        }


#: Illustrative round-number yields used ONLY when FRED is unreachable
#: and no cache exists.  Deliberately dateless: these are assumed
#: inputs, not a market snapshot, and must be reported as such.
FALLBACK_SNAPSHOT = TreasuryYieldSnapshot(
    yields_pct={
        0.25: 4.30,
        0.5: 4.30,
        1.0: 4.20,
        2.0: 4.10,
        3.0: 4.10,
        5.0: 4.20,
        7.0: 4.30,
        10.0: 4.40,
        20.0: 4.70,
        30.0: 4.60,
    },
    observation_date=None,
    retrieval_date=None,
    source="FALLBACK illustrative snapshot (FRED unreachable, no cache); "
    "assumed yields, not market data",
    is_fallback=True,
)


def _fetch_csv(url: str, timeout: float, attempts: int = 3) -> str:
    """GET a fredgraph CSV payload, retrying transient network failures."""
    last_error: Exception | None = None
    for _ in range(attempts):
        # No custom User-Agent: FRED throttles unfamiliar agents on
        # this endpoint, while the default urllib agent is served
        # promptly.
        request = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except Exception as exc:  # network/proxy hiccup: retry, then give up
            last_error = exc
    raise RuntimeError(f"FRED download failed for {url}") from last_error


def _parse_series_csv(text: str, series_id: str) -> dict[str, float]:
    """Parse one fredgraph CSV payload into {iso_date: yield_pct}."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or len(rows[0]) < 2:
        raise ValueError(f"unexpected FRED payload for {series_id}")
    out: dict[str, float] = {}
    for row in rows[1:]:
        if len(row) < 2:
            continue
        obs_date, value = row[0].strip(), row[1].strip()
        if not obs_date or value in ("", "."):
            continue  # FRED marks missing observations with '.'
        out[obs_date] = float(value)
    if not out:
        raise ValueError(f"no observations returned for {series_id}")
    return out


def _parse_multi_series_csv(text: str) -> dict[str, dict[str, float]]:
    """Parse a multi-series fredgraph payload into {series: {date: pct}}."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("unexpected FRED payload: no header")
    date_field = reader.fieldnames[0]
    per_series: dict[str, dict[str, float]] = {
        series_id: {} for series_id in FRED_TREASURY_SERIES
    }
    for row in reader:
        obs_date = (row.get(date_field) or "").strip()
        if not obs_date:
            continue
        for series_id in FRED_TREASURY_SERIES:
            value = (row.get(series_id) or "").strip()
            if value not in ("", "."):
                per_series[series_id][obs_date] = float(value)
    if any(not values for values in per_series.values()):
        raise ValueError("multi-series FRED payload missing a series")
    return per_series


def download_treasury_yields(
    as_of: date | None = None,
    lookback_days: int = 21,
    timeout: float = 60.0,
) -> TreasuryYieldSnapshot:
    """Download the latest complete Treasury par-yield snapshot from FRED.

    A single multi-series ``fredgraph.csv`` request fetches every
    constant-maturity series at once (the endpoint may return the full
    history; the snapshot date is selected client-side).  If that
    request fails, each series is fetched individually over a short
    lookback window ending at ``as_of``.  Either way the snapshot date
    is the most recent date on which *every* series has an observation,
    so the curve is a genuine single-day snapshot rather than a mix of
    dates, and it must fall inside the lookback window.
    """
    end = as_of or date.today()
    start = end - timedelta(days=lookback_days)
    try:
        url = FRED_CSV_URL.format(
            series=",".join(FRED_TREASURY_SERIES)
        ) + f"&cosd={start.isoformat()}&coed={end.isoformat()}"
        per_series = _parse_multi_series_csv(_fetch_csv(url, timeout))
    except Exception:
        per_series = {}
        for series_id in FRED_TREASURY_SERIES:
            url = (
                FRED_CSV_URL.format(series=series_id)
                + f"&cosd={start.isoformat()}&coed={end.isoformat()}"
            )
            per_series[series_id] = _parse_series_csv(
                _fetch_csv(url, timeout), series_id
            )

    common_dates = [
        d
        for d in set.intersection(*(set(v) for v in per_series.values()))
        if start.isoformat() <= d <= end.isoformat()
    ]
    if not common_dates:
        raise ValueError("no date with a complete set of Treasury yields in window")
    obs_date = max(common_dates)
    yields_pct = {
        tenor: per_series[series_id][obs_date]
        for series_id, tenor in FRED_TREASURY_SERIES.items()
    }
    return TreasuryYieldSnapshot(
        yields_pct=yields_pct,
        observation_date=obs_date,
        retrieval_date=date.today().isoformat(),
        source=(
            "FRED (Federal Reserve Bank of St. Louis), Market Yield on U.S. "
            "Treasury Securities at Constant Maturity, via "
            "https://fred.stlouisfed.org/graph/fredgraph.csv"
        ),
    )


def save_snapshot(snapshot: TreasuryYieldSnapshot, path: str = DEFAULT_CACHE_PATH) -> str:
    """Cache a snapshot as CSV with a provenance header.

    The header lines (prefixed ``#``) record source, series, observation
    and retrieval dates; the body is ``tenor_years,series_id,par_yield_pct``.
    Fallback snapshots are refused: assumed yields must never be cached
    in a form that could later be mistaken for downloaded data.
    """
    if snapshot.is_fallback:
        raise ValueError("refusing to cache the fallback snapshot as market data")
    path = os.path.normpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tenor_to_series = {t: s for s, t in snapshot.series.items()}
    with open(path, "w", newline="") as fh:
        fh.write("# Treasury constant-maturity par yields (percent)\n")
        fh.write(f"# source: {snapshot.source}\n")
        fh.write(f"# observation_date: {snapshot.observation_date}\n")
        fh.write(f"# retrieval_date: {snapshot.retrieval_date}\n")
        fh.write(
            "# series: "
            + ", ".join(f"{s}={t:g}y" for s, t in snapshot.series.items())
            + "\n"
        )
        writer = csv.writer(fh)
        writer.writerow(["tenor_years", "series_id", "par_yield_pct"])
        for tenor in snapshot.tenors:
            writer.writerow([tenor, tenor_to_series[tenor], snapshot.yields_pct[tenor]])
    return path


def load_cached_snapshot(path: str = DEFAULT_CACHE_PATH) -> TreasuryYieldSnapshot:
    """Load a snapshot previously written by :func:`save_snapshot`."""
    path = os.path.normpath(path)
    meta: dict[str, str] = {}
    yields_pct: dict[float, float] = {}
    series: dict[str, float] = {}
    with open(path, newline="") as fh:
        body_lines = []
        for line in fh:
            if line.startswith("#"):
                if ":" in line:
                    key, _, value = line[1:].partition(":")
                    meta[key.strip()] = value.strip()
            else:
                body_lines.append(line)
    for row in csv.DictReader(io.StringIO("".join(body_lines))):
        tenor = float(row["tenor_years"])
        yields_pct[tenor] = float(row["par_yield_pct"])
        series[row["series_id"]] = tenor
    if not yields_pct:
        raise ValueError(f"no yield rows in cache file {path}")
    return TreasuryYieldSnapshot(
        yields_pct=yields_pct,
        observation_date=meta.get("observation_date"),
        retrieval_date=meta.get("retrieval_date"),
        source=meta.get("source", "cached FRED Treasury yields"),
        series=series,
        is_fallback=False,
    )


def load_treasury_yields(
    cache_path: str = DEFAULT_CACHE_PATH,
    refresh: bool = False,
) -> TreasuryYieldSnapshot:
    """Return Treasury yields, preferring cache, then FRED, then fallback.

    Order: (1) existing cache, unless ``refresh``; (2) live FRED
    download, which is then cached; (3) the labelled fallback snapshot.
    Network failures therefore degrade to clearly-flagged assumed
    inputs instead of silently stale or invented "real" data.
    """
    cache_path = os.path.normpath(cache_path)
    if not refresh and os.path.exists(cache_path):
        return load_cached_snapshot(cache_path)
    try:
        snapshot = download_treasury_yields()
    except Exception:
        if os.path.exists(cache_path):
            return load_cached_snapshot(cache_path)
        return FALLBACK_SNAPSHOT
    save_snapshot(snapshot, cache_path)
    return snapshot


if __name__ == "__main__":  # pragma: no cover - manual refresh entry point
    snap = load_treasury_yields(refresh=True)
    print(json.dumps(snap.provenance(), indent=2))
