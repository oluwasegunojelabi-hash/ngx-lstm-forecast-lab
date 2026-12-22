# NGX Data Sources - Defensible Provenance for the Dissertation

Research brief answering: *where can we get ~10+ years of daily OHLCV for ZENITHBANK, GTCO, DANGCEM,
MTNN and TRANSCORP that survives examiner scrutiny, if the official NGX access request stalls?*

> Method: multi-source web research with adversarial verification (22 of 25 claims confirmed 2/3+ votes).
> Each claim below is backed by a primary NGX/terms-of-service source. Figures marked ⚠ need a live re-check.

## Headline

**You do not actually need to wait for an NGX "approval".** The Nigerian Exchange sells historical
per-equity OHLCV off the shelf through its **X-DataPortal → "Equity Level 1 Historical"** product, and
**NGX gives an 80% discount to master's students** (50% to doctoral). So the defensible path is to *buy*
the official data cheaply, not to hope for a free grant.

- **Primary source (recommended):** NGX X-DataPortal "Equity Level 1 Historical" (or the NGX Historical Data
  Request Form), purchased with the student discount.
- **Cross-check source:** Yahoo Finance and/or Investing.com, used **only** for sampled-date spot checks.
- ⚠ **Compliance (important for our GitHub plan):** NGX's licence forbids redistributing a continuous series,
  and Yahoo/Investing.com forbid scraping + redistribution. **Do not publish the raw CSVs publicly** - not in
  the public repo, not in a thesis appendix. Publish code, models, figures and metrics; keep `data/` private.

## Source comparison

| Source | Covers the 5 stocks? | History | Access | Licence / redistribution | Role |
|---|---|---|---|---|---|
| **NGX X-DataPortal - Equity Level 1 Historical** | Yes (official) | EOD back to **1996** | Paid; **80% MSc discount**; free tier capped at 7 days | Formal licence, **no academic exemption**, no redistribution of continuous series | ✅ **Primary** |
| **NGX Historical Data Request Form** | Yes | to 1996 | Email request + fee | Same licence regime | ✅ Primary (alt channel) |
| **Yahoo Finance** | Partial/unreliable for NGX; `yfinance` hits undocumented endpoints | varies | Free web | ToS bars automated collection "for any purpose"; personal licence only | ⚠ Cross-check only |
| **Investing.com** | Yes (e.g. ZENITHBANK page) | long | Free web | Personal/non-commercial only; no scraping; data partly 3rd-party (MSCI) → not originator | ⚠ Cross-check only |
| **stockanalysis.com** | Carries all 5 NGX tickers with a History tab | up to "Max" | Free web | Aggregator ToS; not an originator | ⚠ Convenience cross-check |
| afx.kwayisi.org, african-markets, Stooq, EODHD, Marketstack, Alpha Vantage, Twelve Data, FMP, Bloomberg/Refinitiv/WRDS | **Not confirmed** in this pass | - | - | - | Unassessed - verify before relying |

## Academic precedent (cite these to defend the design)

- **Joeffrey, Okeke, Jaben & Navokhi (2026)**, *Forecasting Nigerian Stock Prices Using LSTM and ARIMAX*,
  Lafia Journal of Scientific & Industrial Research 4(2) - a peer-reviewed NGX LSTM study that cites the
  **NGX + Yahoo Finance + Investing.com** triad. This legitimises our primary-plus-cross-check design.
- **Ojo & Okafor (2024)** sourced directly from the **Nigerian Stock Exchange website**, selecting equities
  with 20+ years of history (2001–2022), *including Zenith Bank and GTBank* - evidence the official source
  yields the depth we need for the target stocks.

## Drop-in wording for Chapter 3.2.2 (adapt the bracketed facts to what you actually do)

> Historical daily market data for the selected equities were obtained from the Nigerian Exchange (NGX), the
> originating authority for Nigerian equity market data, via its X-DataPortal *Equity Level 1 Historical*
> product [purchased under NGX's postgraduate student concession / requested through the NGX Historical Data
> Request Form] on [date]. For each stock the dataset comprises the date, open, high, low, close and traded
> volume at daily frequency, covering [start]–[end]. To assess data quality, the NGX series were cross-checked
> against [Yahoo Finance / Investing.com] on a random sample of [n] dates, following the multi-source approach
> used in prior NGX forecasting work (Joeffrey et al., 2026; Ojo & Okafor, 2024); discrepancies were [none /
> resolved as follows]. In line with the NGX market-data licence, the raw continuous series is not
> redistributed with this work; only derived results, figures and model artefacts are published.

## Must verify before you finalise (research caveats)

1. ⚠ **Current price & net cost** after the 80% discount - the ~NGN 45,000/yr figure comes partly from a
   **2018 pricelist**; confirm 2026 pricing with NGX (`ddinnovation@ngxgroup.com`, `marketdata@ngxgroup.com`).
2. ⚠ **Corporate-action adjustment** - the Equity Level 1 field list confirms OHLCV but **not** whether the
   series is split/bonus-adjusted. Ask NGX at purchase; if unadjusted, adjust manually or get Level 2.
3. The free NGX document library (daily price-list PDFs, published one trading day at a time) may allow a
   zero-cost but tedious reconstruction - worth asking about if budget is the blocker.
4. Sources not confirmed in this pass (afx.kwayisi, Stooq, EODHD, Marketstack, Alpha Vantage, etc.) should be
   checked individually before being cited for all five tickers.

### Key source links
- NGX Historical Data: https://ngxgroup.com/exchange/data/historical-data/
- NGX X-DataPortal: https://ngxgroup.com/exchange/data/x-dataportal/
- NGX pricing/policies: https://ngxgroup.com/exchange/data/data-pricing-policies-contracts/
- NGX End User Agreement (licence): https://doclib.ngxgroup.com/market_data-site/market-data-services-site/Data%20Policies/NSE%20End%20User%20Agreement.pdf
- Precedent (LJSIR 2026): https://lafiascijournals.org.ng/index.php/ljsir/article/view/789
- Precedent (Ojo & Okafor 2024): https://arxiv.org/abs/2507.01964
