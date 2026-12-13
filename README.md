# Do layoff notices predict unemployment claims?

MSDS 696 Practicum II, curated entry 10. Colorado WARN layoff notices (CDLE, 2021–2026) against Colorado weekly initial unemployment claims (FRED COICLAIMS).

## The answer

Layoff notices did not make a four-week claims forecast better. Over 95 test weeks (January 2025 – October 2026), the simple seasonal forecast missed by **234.5** claims a week on average. The same kind of forecast with notices added missed by **279.5**. The difference is **+45.0** claims a week, with a 95% range of **−8.7 to +97.3**, in a typical week of about 3,100 claims.

**Recommendation** to the director of rapid response at the Colorado Department of Labor and Employment (CDLE): plan 2027 with the simple seasonal forecast. Keep using notices for outreach to employers and workers. If claims stay above 4,500 a week for four weeks in a row, re-run this test, because the 95 test weeks had no recession.

## Rerun everything

From the repository root:

```
pip install -r requirements.txt
python3 code/run_all.py
```

The script runs the seven steps below in order and finishes in about 30 seconds. It prints the headline at the end: 234.5, 279.5 and +45.0.

## Repository layout

| Path | What it is |
| --- | --- |
| `data/CO_WARN_2021.csv` … `CO_WARN_2026.csv` | CDLE WARN sheets, downloaded 30 Oct 2026, with personal contact columns removed (see Privacy) |
| `data/COICLAIMS.csv` | FRED weekly initial claims for Colorado, not seasonally adjusted, downloaded 30 Oct 2026 |
| `code/` | The analysis, one script per step |
| `week3/` … `week8/` | Results files and charts each step writes |

| # | Script | Writes |
| --- | --- | --- |
| 1 | `code/profile_warn.py` | Six sheets in two layouts normalised to one table: `data/warn_notices_normalised.csv` |
| 2 | `code/dedupe_warn.py` | 346 filing lines collapsed to 274 notices: `data/warn_notices_deduped.csv`, weekly series `data/weekly_warn_claims_v2.csv` |
| 3 | `code/three_things_wk3.py` | Scale, lead time and big-notice-week comparison: `week3/wk3_findings.json` |
| 4 | `code/method_wk4.py` | The 95-week test of every forecast: `week4/wk4_results.json`, `week4/wk4_holdout_predictions.csv` |
| 5 | `code/recommend_wk5.py` | The headline number, its range and the caveat checks: `week5/wk5_results.json`, `week5/Wk5_recommendation_chart.png` |
| 6 | `code/appendix_wk7.py` | Seasonal-pattern check: `week7/Wk7_appendix_seasonal_check.png` |
| 7 | `code/granger_wk8.py` | Granger test at lags 1–8, prewhitened cross-correlation, claims chart: `week8/` |

## Problem and stakeholder

**Question:** do Colorado weeks with more workers named in WARN notices lead a rise in state initial claims, and does adding the notices to a claims forecast make it more accurate four weeks ahead?

**Who acts on it:** the rapid-response coordinator, who staffs job-search and claim-filing events after layoffs, and the director of rapid response at CDLE, who signs off the planning number. Both roles are set up for this course; CDLE’s real reporting line may differ.

**Narrowed from the curated starter question** by place (Colorado only), period (2021–2026, early 2021 tested with and without), population (all new notices, weighted by Colorado workers named, with a 50-plus sensitivity series) and stakeholder.

## Data preparation and what each choice cost

| Decision | Why | Cost |
| --- | --- | --- |
| Join by Saturday-ending week, not by ID | The two sources share no key | A notice and a claim can’t be matched to the same person |
| Time axis is the **notice date**, not the layoff date | Notice date is 99.7% complete; 22 of the 29 missing layoff dates are in 2023 (chi-square p = 0.0001) | Loses the exact timing of the layoff itself |
| Update rows replace the original headcount; supplements add to it | “Updated from 65 to 49” replaces; a supplement is a second letter naming more workers | Matching is by employer’s first word, which needed a manual fix (T&H/KIRA was matching T-Mobile) |
| Same employer + same date collapsed to one notice | Safeway filed 10 store rows on one day; SSI Venture 19 | 346 lines → 274 notices |
| Text and impossible values set to missing, raw kept beside parsed | “No Change”, “7 of 193”, a 2002 received date | 26 of 346 rows have no usable Colorado headcount |
| January–March 2021 dropped from the main window | Claims were 2 to 9 times a typical week | Tested with and without in step 7 |
| Series is “workers noticed”, not “layoffs” | Notices name workers; Southwest cancelled 556 furloughs after its notice | Overstates layoffs where notices are rescinded |

## The four questions from Week 1

**Label.** Weekly Colorado initial unemployment claims (FRED COICLAIMS, DOL ETA-539), not seasonally adjusted. Forecasts are compared with the claims that actually came in.

**Negatives.** Weeks with no published notice: 135 of 304 weeks (44%). These are weeks without a *published large-employer notice*, not weeks without layoffs. Small employers and events under the WARN threshold never appear.

**Features that existed at decision time.** At a forecast made in week *t*, the model uses claims through week *t* and only notices filed on or before *t* (`method_wk4.py` rebuilds the WARN features from notice-level rows at each origin). Layoff begin and end dates are used only through notices already on file. One week was checked by hand: 18 July 2026 had 1,449 scheduled workers from six notices, all filed in April. Known gap: FRED serves the latest revision of each claims value, not the first print.

**Sampling frame.** Notices CDLE chose to publish on its yearly WARN sheets, 2021 to October 2026, joined to all initial claims filed in Colorado. Every conclusion is about published large-employer notices and total state claims, not layoffs in general.

## Statistics: the Week 1 plan and what it found

| Planned in Week 1 | Done | Result |
| --- | --- | --- |
| Prewhitened cross-correlation, 95% bounds | Step 4 (training window) and step 7 (full window) | Training window, n = 192: no lag 0–8 outside ±0.144. Full window, n = 287: lag 1 is just outside (0.135 against ±0.116); no other lag 0–12 is |
| Granger F-test of WARN on claims at lags 1–8, with and without Jan–Mar 2021, with the 50-plus series | Step 7 | No lag significant after allowing for 8 tests. The smallest p-value is 0.040 (lag 2, without Jan–Mar 2021); with Jan–Mar 2021 the smallest is 0.056; 50-plus series 0.052–0.064 |
| Diebold-Mariano test, claims-only vs claims + WARN, rolling origins, 4 and 8 weeks ahead | Step 4 | Claims history + notices vs claims history only: 279.5 vs 268.9, DM p = 0.65 at 4 weeks; 370.2 vs 365.6, p = 0.87 at 8 weeks |

**Changed from the plan:** the Diebold-Mariano test uses absolute error rather than squared error, because the decision is planned in claims per week and absolute error is in those units. On squared error (root mean squared error) the notices still lose: 375.3 against 334.5 for claims history alone.

**Conclusion against the Week 1 decision rule.** The proposal said: if the Granger test does not reject at 5% or the Diebold-Mariano test shows no gain, keep staffing off the claims series. Neither showed a usable lead. The one borderline signal (cross-correlation at one week) is too short for a four-week plan and did not improve any forecast.

**Floor comparison, changed.** Week 1 planned claims after 100-plus-worker weeks against weeks with none, same quarter. Step 3 ran the comparison at 200, 300 and 500 workers with a bootstrap interval and a month-of-year control. At 500+ the after-weeks ran 16% higher, but controlling for month shrank it to 2% (p = 0.22): the big-notice weeks fall in high-claims months.

## Limits

- No recession in the 95 test weeks. The worst week was 4,539 claims; the 2020 peak was 104,572.
- The seasonal pattern matters. Built from 2022–2024 instead of 2010–2019, the simple forecast misses by 317 and loses to the notices (280). Same week last year, which uses no pattern at all, still wins at 238.
- Most of the 45-claim gap (116 claims a week) comes from the second half of 2025. The notices were worse in all four half-years.
- After big layoffs, claims came in below the forecast. Late filing after severance is one possible reason; it has not been confirmed.
- The fitted claims-history model ran about 150 claims a week low. The recommended forecast does not use it.
- Gradient boosting results vary slightly across scikit-learn versions (332.0 in the original run, 333.8 here). No boosting number is in the recommendation.

## New to me

Lead-lag analysis of two time series (prewhitening, cross-correlation bounds, Granger test) and Diebold-Mariano forecast comparison. Prewhitening is in `method_wk4.py` (AR(4) filter on each series) and `granger_wk8.py`; the Granger test is in `granger_wk8.py`; Diebold-Mariano with Newey-West variance and the Harvey small-sample correction is `dm()` in `method_wk4.py`.

## Coverage map, Week 1 against the work

| Course | Where it shows up |
| --- | --- |
| MSDS 600 Intro to Data Science | The whole arc: narrowed question, named decision-maker, two public sources, cleaned, analysed, delivered as a recommendation |
| MSDS 610 Data Engineering | `profile_warn.py`: three layouts (93–98-column form exports, a 16/17-column curated layout, a FRED series) normalised by a per-year column map |
| MSDS 640 Ethics / Privacy | Contact names, phones, emails, addresses, union contacts and free-text comments removed from the published sheets (see Privacy); conclusions stated in terms of the frame |
| MSDS 650 Data Analytics | Workers noticed chosen over notice count; missing-values check by year that chose the notice date |
| MSDS 660 Experimental Design | Prewhitening, cross-correlation bounds, Granger F-test, with/without sensitivity runs (`granger_wk8.py`) |
| MSCC 697 Research Methods | The frame and limits stated above |
| MSDS 680 Machine Learning | Rolling-origin forecasts refit weekly, a fitted autoregression, gradient boosting as the alternative (`method_wk4.py`) |
| MSDS 670 Data Visualization | `week8/Wk8_claims_with_big_notices.png` (claims with each 500+ notice week marked), `week8/Wk8_prewhitened_ccf.png`, `week5/Wk5_recommendation_chart.png` |
| MSDS 655 Business Intelligence | **Changed.** Week 1 planned a lookup of notice size and week offset that would trigger an event booking. With no usable lead there is nothing to look up, so the operating rule became the 4,500-claims re-test trigger |

**Not done:** the Texas replication (a stretch goal) and the two-digit NAICS sector recode. Neither changes the answer.

## Privacy

The 2021–2023 WARN sheets are form exports that include contact names, phone numbers, email addresses, street addresses and union representatives. This repository removes those columns, the FEIN column (three cells held email addresses) and the free-text comments column. The analysis uses only employer, dates, headcounts, sector and the update flag, and produces identical results on the cleaned files.

## Sources

- Colorado Department of Labor and Employment, WARN list: https://cdle.colorado.gov/employers/layoff-separations/layoff-warn-list
- FRED, Initial Claims in Colorado (COICLAIMS): https://fred.stlouisfed.org/series/COICLAIMS
