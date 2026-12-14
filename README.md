# Fixed-Income Risk and Hedging

Fixed-income risk modeling covering bond valuation, duration-based sensitivity measures and interest rate hedging, including instruments whose risk profile is not obvious from maturity alone.

## Scope

- Bond valuation
- Macaulay and modified duration
- Dollar duration
- Floating-rate bonds
- Inverse floaters
- Zero-coupon bonds
- Interest rate hedging
- Portfolio repricing under rate scenarios
- Interest rate sensitivity analysis

## Implementation

A Python library (`src/fixed_income/`) with:

- `curve.py` — flat and interpolated zero curves, forward rates, parallel/twist shifts
- `bonds.py` — fixed-coupon, zero-coupon, floating-rate and inverse-floater instruments; price, yield to maturity, Macaulay/modified/dollar duration (DV01) and convexity. Modified duration and convexity use symmetric repricing, so floater coupons respond to rate moves instead of being treated as fixed.
- `portfolio.py` — position/portfolio aggregation, exact scenario repricing, duration and duration-plus-convexity approximations, DV01 hedge sizing and hedge-effectiveness evaluation

Run the scenario and tests from the repository root:

```bash
pip install -r requirements.txt
python scripts/hedging_scenario.py
python -m unittest discover -s tests -v
```

## Results

From `scripts/hedging_scenario.py` on a stylised upward-sloping curve (3M 4.3% to 30Y 4.6%; illustrative levels, not a market snapshot). Full output in `results/summary.json`; figures in `results/`.

Per 100 face, 10-year maturity:

| Instrument | Price | Macaulay dur. | Modified dur. | DV01 |
|---|---:|---:|---:|---:|
| Fixed coupon 4% | 98.23 | 8.31 | 7.97 | 0.078 |
| Zero coupon | 65.64 | 10.00 | 9.59 | 0.063 |
| Floater (flat) | 100.00 | 8.32 | 0.00 | 0.000 |
| Floater (+50bp spread) | 104.07 | 8.19 | 0.18 | 0.002 |
| Inverse floater (2x leverage) | 94.68 | 8.29 | 24.80 | 0.235 |

The inverse floater's modified duration of about 24.8 — roughly three times the fixed-coupon bond of the same maturity — is the central risk result: leveraged inverse floaters concentrate rate exposure far beyond what maturity or Macaulay duration suggests. The flat floater prices exactly at par with near-zero duration, as theory requires.

A three-bond portfolio (3Y/7Y/15Y, 1,000,000 face each; value 3,008,760; modified duration 6.49; DV01 1,951) hedged by shorting 2.457 units of a 10Y benchmark (residual DV01 ≈ 0):

| Parallel shift | Unhedged P&L | Hedged P&L |
|---:|---:|---:|
| −200bp | +434,906 | +3,069 |
| −100bp | +205,788 | +648 |
| +100bp | −185,410 | +454 |
| +200bp | −352,969 | +1,504 |

Residual hedged P&L is the convexity mismatch between portfolio and hedge instrument, reported rather than hidden. All 23 unit tests pass, including analytic checks (par bond pricing, zero-coupon duration equals maturity, floater at par on reset, hedge neutralises DV01).

## Status

Repository reconstruction in progress. The Python implementation above is a reconstructed implementation built from the documented methodology and tested as described; original materials are still being recovered, and original numerical results will be verified against them before being presented as the original project's results.

## Limitations

- Duration measures are local approximations; large rate moves require full repricing and convexity adjustment.
- Inverse floaters concentrate rate risk in ways duration alone can understate.

## Future Improvements

- Convexity and effective duration under option-adjusted scenarios
- Hedge effectiveness backtesting
