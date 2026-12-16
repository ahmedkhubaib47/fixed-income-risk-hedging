# Data

`fred_treasury_yields.csv` is a cached snapshot of U.S. Treasury
constant-maturity par yields from FRED (Federal Reserve Bank of
St. Louis), series DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5, DGS7,
DGS10, DGS20 and DGS30, retrieved from the public
`https://fred.stlouisfed.org/graph/fredgraph.csv` endpoint. The file
header records the observation date of the yields and the retrieval
date; the analysis scripts read this cache so results are reproducible
against a stated market snapshot. Refresh it explicitly with:

```bash
python scripts/fetch_fred_curve.py
```

If FRED is unreachable and no cache exists, the code falls back to a
small set of round, illustrative yields that is explicitly labelled as
a fallback (no observation date) wherever it is reported; fallback
yields are never written to this cache.
