# Fixed-Income Risk and Hedging

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

Fixed-income risk modeling covering bond valuation, duration-based sensitivity measures and interest rate hedging, including instruments whose risk profile is not obvious from maturity alone. The library values fixed-coupon, zero-coupon, floating-rate and leveraged inverse-floater bonds; measures modified/effective duration, convexity and key-rate exposures by full repricing; bootstraps a zero curve from real Treasury par yields; immunizes a liability; prices a callable bond on a calibrated binomial tree; and compares DV01 versus key-rate hedges under curve twists.

## Research question and contribution

Where does a single duration number misstate interest rate risk —
across instrument types (floater, leveraged inverse floater, callable)
and across curve shapes (parallel shifts versus twists) — and how much
of that gap do key-rate exposures and key-rate hedges close? The
contribution is a full-repricing measurement framework, calibrated to
a stated real Treasury curve, that quantifies each gap on the same
curve: effective duration and convexity by repricing, key-rate DV01
profiles that sum back to modified duration, Redington immunization
with its convexity cushion tested under twists, callable pricing on a
curve-calibrated binomial tree, and a DV01-versus-key-rate hedge
comparison under stated twist scenarios.

## Problem

Maturity and a single duration number do not describe interest rate
risk adequately. Floating-rate and leveraged inverse-floater bonds,
callable bonds, and portfolios exposed to non-parallel curve twists
can carry exposures that a parallel-shift measure understates or
misallocates across maturities. This project measures those exposures
by full repricing and compares hedge constructions under stated twist
scenarios.

## Scope

- Bond valuation (fixed, zero-coupon, floater, inverse floater, callable)
- Macaulay, modified and effective duration; dollar duration (DV01); convexity
- Key-rate durations and DV01 profiles across curve nodes
- Zero-curve bootstrapping from Treasury constant-maturity par yields (FRED)
- Interest rate hedging: single-instrument DV01 hedge vs multi-instrument key-rate hedge
- Liability immunization (duration matching with a convexity cushion)
- Callable bond pricing on a Black-Derman-Toy-style binomial tree
- Portfolio repricing under parallel and twist (steepener/flattener/butterfly) scenarios

## Implementation

A Python library (`src/fixed_income/`) with:

- `curve.py` — flat and interpolated zero curves, forward rates, parallel/twist shifts
- `bonds.py` — fixed-coupon, zero-coupon, floating-rate and inverse-floater instruments; price, yield to maturity, Macaulay/modified/dollar duration (DV01) and convexity. Modified duration and convexity use symmetric repricing, so floater coupons respond to rate moves instead of being treated as fixed.
- `portfolio.py` — position/portfolio aggregation, exact scenario repricing, duration and duration-plus-convexity approximations, DV01 hedge sizing and hedge-effectiveness evaluation
- `market_data.py` — FRED Treasury constant-maturity yields (DGS3MO–DGS30) with a provenance-stamped cache in `data/` and a clearly labeled fallback if FRED is unreachable
- `bootstrap.py` — sequential par-to-zero bootstrapping; linear interpolation on annually-compounded zero rates, flat extrapolation
- `risk.py` — effective duration/convexity and key-rate durations via tent-shaped node bumps (the tents form a partition of unity, so key-rate durations sum to modified duration)
- `immunization.py` — Redington immunization: match liability PV and DV01, verify the convexity cushion, reprice surplus under shifts and twists
- `tree.py` — BDT-style lognormal binomial short-rate tree calibrated to the zero curve (Arrow-Debreu state prices, sequential level solve) and Bermuda callable bond pricing by backward induction
- `scenarios.py` — stated twist scenarios (node shifts in bp), instrument scenario P&L, and DV01-vs-key-rate hedge residuals

Scripts:

- `scripts/hedging_scenario.py` — instrument table, portfolio shocks and DV01 hedge on a **stylized** curve (illustrative levels, labeled as such)
- `scripts/fetch_fred_curve.py` — refresh the cached FRED Treasury snapshot in `data/`
- `scripts/extended_analysis.py` — real-curve calibration, key rates, immunization, callable pricing, twist grid and hedge comparison; writes `results/extended_summary.json`, `results/summary.md` and PNG+SVG figures

## Data and curve calibration

Real-curve results use Treasury constant-maturity par yields from FRED (Federal Reserve Bank of St. Louis), **observation date 2026-12-14**, retrieved 2026-12-16 and cached in `data/fred_treasury_yields.csv` with source, series and dates in the file header (see `data/README.md`). Par yields (%): 3M 4.39, 6M 4.58, 1Y 4.69, 2Y 4.72, 3Y 4.70, 5Y 4.70, 7Y 4.76, 10Y 4.86, 20Y 5.28, 30Y 5.24.

The zero curve is bootstrapped node by node: each par yield defines a semiannual-coupon par bond that must reprice to exactly 100 on the zero curve (maturities under six months are treated as single-cash-flow instruments). Zero rates between nodes are linearly interpolated; the same interpolation is used inside the bootstrap, so it is internally consistent. Bootstrapped zero rates (%): 3M 4.463, 6M 4.632, 1Y 4.746, 2Y 4.777, 3Y 4.755, 5Y 4.755, 7Y 4.825, 10Y 4.946, 20Y 5.543, 30Y 5.396. Every input par bond reprices to par with error below 1e-12. ![Treasury par and bootstrapped zero curve](results/treasury_par_and_zero_curve.png)

**Access and reuse.** The snapshot is Board of Governors H.15
constant-maturity yields retrieved through FRED's public
`fredgraph.csv` endpoint (no account or API key required); see
[`data/README.md`](data/README.md) for series, dates, and the refresh
command. Cite the Board of Governors as the source and FRED (Federal
Reserve Bank of St. Louis) as the access route, and check the FRED
terms of use before redistributing the snapshot. The stylized curve,
twist scenarios, liability, and volatility assumption are illustrative
inputs defined in the code, not market data.

Results below are labeled **real curve** (this FRED snapshot) or **stylized curve** (the illustrative 3M 4.3% → 30Y 4.6% curve in `scripts/hedging_scenario.py`). Scenario shifts, the callable bond's volatility and the liability are stated assumptions, not market data.

## Methods

All risk measures are computed by full repricing under bumped or shifted curves (details under Methodology notes below); the callable bond is priced by backward induction on a binomial tree calibrated to the bootstrapped zero curve, and hedges are sized once on the base curve and repriced exactly under each scenario.

## Results

### Instruments: real curve vs stylized curve

Per 100 face, 10-year maturity. Full output in `results/extended_summary.json` (real) and `results/summary.json` (stylized).

| Instrument | Real price | Real mod. dur. | Real convexity | Stylized price | Stylized mod. dur. |
|---|---:|---:|---:|---:|---:|
| Fixed coupon 4% | 93.22 | 7.87 | 77.4 | 98.23 | 7.97 |
| Zero coupon | 61.71 | 9.53 | 99.9 | 65.64 | 9.59 |
| Floater (flat) | 100.00 | 0.00 | 0.0 | 100.00 | 0.00 |
| Floater (+50bp spread) | 103.94 | 0.18 | 1.3 | 104.07 | 0.18 |
| Inverse floater (2x leverage) | 79.67 | 27.63 | 271.6 | 94.68 | 24.80 |

On both curves the inverse floater's modified duration (27.6 real, 24.8 stylized) is roughly three times the fixed-coupon bond of the same maturity — the central risk result: leveraged inverse floaters concentrate rate exposure far beyond what maturity or Macaulay duration (8.74 real) suggests. The higher real curve level depresses its price much more than the fixed bond's, because its coupons fall as reference rates rise. The flat floater prices exactly at par with zero duration on both curves, as theory requires.

### Convexity and key-rate exposures (real curve)

Effective convexity is large and positive for the inverse floater (271.6) and zero (99.9), modest for the fixed bond (77.4) and negligible for floaters. Key-rate durations (nodes 0.5/2/5/10/20/30y, tent bumps) decompose modified duration by curve segment and sum back to it (portfolio: 6.276 vs modified 6.276; inverse floater: 27.633 vs 27.633).

| Node | Portfolio key-rate DV01 | Inverse floater key-rate dur. | Fixed 10y key-rate dur. |
|---:|---:|---:|---:|
| 0.5y | 9.1 | 0.11 | 0.03 |
| 2y | 217.3 | 0.71 | 0.20 |
| 5y | 495.6 | 2.45 | 0.70 |
| 10y | 702.0 | 24.36 | 6.94 |
| 20y | 371.1 | 0.00 | 0.00 |
| 30y | 0.0 | 0.00 | 0.00 |

The three-bond portfolio (3Y/7Y/15Y, 1,000,000 face each; real-curve value 2,860,429; modified duration 6.28; DV01 1,795) carries exposure across the 2–20y segment, peaking at 10y. The inverse floater's exposure is overwhelmingly concentrated at the 10y node (24.4 of its 27.6 duration): late-life forward rates drive the leveraged coupon formula, so a long-end twist hits it far harder than a front-end move of the same size. ![Key-rate duration profiles](results/key_rate_profiles.png)

### Immunization (real curve)

A 10,000,000 single-payment liability at 8 years (PV 6,838,331; modified duration 7.629) is funded with a barbell of 3y (4.70% coupon) and 15y (5.00% coupon) bonds, 1,000,000 face per unit: quantities 2.3023 and 4.5765 units match PV and DV01 exactly, and asset convexity (93.6) exceeds liability convexity (65.5) by a cushion of 28.1. Surplus (assets − liability) under parallel shifts is therefore non-negative in both directions:

| Parallel shift | −200bp | −100bp | −50bp | −25bp | +25bp | +50bp | +100bp | +200bp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Surplus | +46,105 | +10,513 | +2,511 | +614 | +587 | +2,296 | +8,783 | +32,180 |

Under twists there is no such guarantee, and the surplus does go negative — bear steepener −38,156, bull steepener −31,597, butterfly belly-down −137,555 (belly-up +134,753; bear flattener +30,247; bull flattener +47,946). Duration matching immunizes against parallel shifts only; the barbell's wing cash flows and the liability's belly payment respond very differently to a butterfly. ![Immunization surplus under parallel shifts](results/immunization_surplus.png)

### Callable bond (real curve, stated vol assumption)

A 5.5% 10-year bond callable at par on coupon dates from year 5, priced on a BDT-style binomial tree (semiannual steps, lognormal short rates, constant relative volatility σ = 12% — an assumption, sensitivity below) calibrated to the real zero curve. The tree reprices every zero-coupon bond on the curve to within 4e-16, and the straight bond on the tree equals its curve price.

| Measure | Straight | Callable |
|---|---:|---:|
| Price (per 100 face) | 105.042 | 102.099 |
| Effective duration (±25bp) | 7.508 | 5.703 |
| Effective convexity (±25bp) | +72.4 | −122.6 |

The embedded issuer call is worth 2.944 per 100 face. Effective convexity is strongly negative: as yields fall, the call caps the price (at −150bp the straight bond is 117.78 but the callable only 110.28, and its effective duration has fallen to 4.65 from 5.70 at base and 6.32 at +100bp). Option value rises with volatility: σ = 8% → 2.299, σ = 12% → 2.944, σ = 16% → 3.620. ![Callable bond price compression](results/callable_price_compression.png)

### Floater / inverse-floater twist grid (real curve)

Stated scenarios (node shifts in bp at 0.25/1/2/5/10/30y, linearly interpolated; see `scenarios.py` for the full table). P&L as % of base price, exact repricing:

| Scenario | Fixed 4% 10y | Floater +50bp | Inverse floater 2x |
|---|---:|---:|---:|
| Parallel +100bp | −7.5% | −0.2% | −25.7% |
| Parallel −100bp | +8.3% | +0.2% | +29.0% |
| Bear steepener | −7.0% | −0.1% | −20.4% |
| Bull steepener | +2.3% | +0.1% | +8.1% |
| Bear flattener | −2.2% | −0.1% | −7.9% |
| Bull flattener | +8.0% | +0.1% | +27.9% |
| Butterfly belly up | −0.5% | −0.1% | −0.9% |
| Butterfly belly down | +0.5% | +0.1% | +3.0% |

The inverse floater loses about a fifth of its value in a bear steepener that costs the fixed bond 7% and the floater almost nothing; bull flatteners (long yields falling) are its mirror-image gain. ![Instrument P&L under twist scenarios](results/twist_scenario_heatmap.png)

### Hedge effectiveness under non-parallel shifts (real curve)

The three-bond portfolio above is hedged two ways, sized once on the base curve and repriced exactly under each twist: (a) DV01 hedge — short 2.3458 units of a 10y par-coupon benchmark; (b) key-rate hedge — short 0.9057/0.9508/0.9009/0.4488 units of 2/5/10/20y par-coupon benchmarks, matching the key-rate DV01 profile in least squares with a total-DV01 constraint. Residual key-rate DV01s after the key-rate hedge are within ±2.7 per node, versus up to −845 at the 10y node for the DV01 hedge.

| Scenario | Unhedged P&L | DV01-hedged | Key-rate-hedged |
|---|---:|---:|---:|
| Parallel +100bp | −170,776 | +317 | +48 |
| Parallel −100bp | +189,035 | +475 | −23 |
| Bear steepener | −134,515 | +23,039 | −631 |
| Bull steepener | +65,207 | +11,531 | −137 |
| Bear flattener | −63,410 | −11,146 | +251 |
| Bull flattener | +169,280 | −10,814 | −284 |
| Butterfly belly up | −31,653 | −18,266 | −343 |
| Butterfly belly down | +32,802 | +18,972 | −93 |

Both hedges work under parallel shifts (residuals are convexity mismatch). Under twists the single-instrument DV01 hedge leaves residuals of 11,000–23,000 — it is neutral to a parallel move but carries a large unmatched key-rate profile — while the key-rate hedge keeps every residual below 650. ![Hedge residuals under twist scenarios](results/hedge_residuals_twists.png)

### Stylized-curve hedging scenario

From `scripts/hedging_scenario.py` on the stylized curve: the three-bond portfolio (value 3,008,760; modified duration 6.49; DV01 1,951) hedged by shorting 2.457 units of a 10Y benchmark (residual DV01 ≈ 0):

| Parallel shift | Unhedged P&L | Hedged P&L |
|---:|---:|---:|
| −200bp | +434,906 | +3,069 |
| −100bp | +205,788 | +648 |
| +100bp | −185,410 | +454 |
| +200bp | −352,969 | +1,504 |

Residual hedged P&L is the convexity mismatch between portfolio and hedge instrument, reported rather than hidden.

## Repository structure

```
src/fixed_income/  curve, bonds, bootstrap, market data, portfolio,
                   risk, immunization, tree, scenarios
scripts/           hedging_scenario.py, extended_analysis.py,
                   fetch_fred_curve.py
data/              cached FRED Treasury snapshot (see data/README.md)
results/           summary JSON/Markdown files and figures
tests/             54 unit tests
```

## Methodology notes

- All risk measures are *effective*: instruments and portfolios are repriced in full under bumped curves, so floater resets, inverse-floater coupon floors and the call option are captured rather than approximated from fixed cash flows.
- Settlement is assumed to fall on a coupon date (no accrued interest); coupons are semiannual; discount factors use annual compounding, `DF(t) = (1 + r(t))^-t`; floaters are valued in a single-curve framework (reference forwards from the valuation curve).
- Key-rate bumps are tent functions peaked at each node, decaying linearly to neighboring nodes and flat beyond the outermost nodes; they sum to one at every tenor, which is why key-rate durations sum to modified duration.
- The callable tree is Black-Derman-Toy in form: `r(i,j) = a_i · exp(σ√dt·(2j−i))`, risk-neutral probabilities 1/2, levels `a_i` calibrated sequentially to the zero curve. Effective duration/convexity reprice on trees recalibrated to shifted curves.
- Twist scenarios are stated node-shift assumptions (roughly a large one-month move), not forecasts or historical episodes.

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/hedging_scenario.py     # stylized-curve scenario -> results/summary.json
python scripts/extended_analysis.py    # real-curve analysis -> results/extended_summary.json, summary.md
python -m unittest discover -s tests -v
python scripts/fetch_fred_curve.py     # optional: refresh the FRED snapshot in data/
```

Environment: Python 3.10 or later with `requirements.txt` (NumPy,
SciPy, Matplotlib). Every computation is deterministic — there are no
random draws and no seeds to set; given the committed FRED snapshot
(observation date 2026-12-14, retrieved 2026-12-16), the scripts
reproduce the reported numbers exactly, offline.

The extended analysis reads the cached FRED snapshot, so it reproduces the numbers above offline; refreshing the snapshot changes the curve date and therefore the real-curve numbers. All 54 unit tests pass, including analytic checks (par bond pricing, zero-coupon duration equals maturity, floater at par on reset, hedge neutralizes DV01, bootstrap reprices par bonds, tree reprices the zero curve, callable ≤ straight, immunized surplus ≥ 0 under parallel shifts, key-rate durations sum to modified duration).

## Status

Repository reconstruction in progress. The Python implementation above is a reconstructed implementation built from the documented methodology and tested as described; original materials are still being recovered, and original numerical results will be verified against them before being presented as the original project's results. The FRED Treasury snapshot in `data/` is real public market data as labeled; the stylized curve, twist scenarios, liability and volatility assumption are illustrative inputs, labeled wherever they are used.

## Limitations

- Duration measures are local approximations; large rate moves require full repricing and convexity adjustment.
- Inverse floaters concentrate rate risk in ways duration alone can understate; the coupon floor (0%) binds only at much higher rates than those modeled here.
- Single-curve valuation: no OIS/term-SOFR basis, no credit spreads, no liquidity or funding adjustments; Treasury par yields are treated as risk-free par yields and sub-6-month tenors as single-cash-flow instruments in the bootstrap.
- Linear interpolation on zero rates can produce jagged forward rates between nodes; a monotone-convex or spline scheme would be smoother.
- The BDT tree uses constant volatility and semiannual steps aligned to coupons; it is calibrated to the curve level only, not to a swaption/cap volatility surface, so the callable option value is conditional on the stated σ.
- Immunization is static: no rebalancing as time passes or yields move, and no protection against twists (demonstrated above) or liability uncertainty.
- Hedge comparisons ignore transaction costs, margin/funding on short positions, and hedge rebalancing.

## Future improvements

- Hedge effectiveness backtesting over historical curve moves
- Volatility-surface calibration (cap/swaption vols) for the callable tree
- Cash-flow dedication and key-rate immunization as alternatives to duration matching

## References

- Black, F., Derman, E. and Toy, W. (1990). A one-factor model of
  interest rates and its application to Treasury bond options.
  *Financial Analysts Journal* 46(1), 33–39.
- Ho, T. S. Y. (1992). Key rate durations: measures of interest rate
  risks. *Journal of Fixed Income* 2(2), 29–44.
- Redington, F. M. (1952). Review of the principles of life-office
  valuations. *Journal of the Institute of Actuaries* 78, 286–340.
- Fabozzi, F. J. *Bond Markets, Analysis, and Strategies*. Pearson.
- Board of Governors of the Federal Reserve System. H.15 Selected
  Interest Rates: Market Yield on U.S. Treasury Securities at Constant
  Maturity (series DGS3MO–DGS30), retrieved from FRED, Federal Reserve
  Bank of St. Louis. https://fred.stlouisfed.org

## Citation

If you use this work, please cite it as below (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{khubaib_fixed_income_risk_hedging_2026,
  author  = {Khubaib, Ahmed},
  title   = {Fixed-Income Risk and Hedging},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/ahmedkhubaib47/fixed-income-risk-hedging}
}
```
