# Footprints of Manipulation in China's A-Share Market

**Phase-level labels from 25 years of enforcement records, an as-of detection model, and a direct answer to whether any of it is worth money.**

![code: MIT](https://img.shields.io/badge/code-MIT-2a78d6) ![labels: CC BY 4.0](https://img.shields.io/badge/labels-CC%20BY%204.0-2a78d6) ![tested on Python 3.13](https://img.shields.io/badge/tested%20on-Python%203.13-52514e)

**[Project page](https://mingyang0601.github.io/ashare-manipulation-footprints/)** · [Report (PDF, 9 pages)](report/ashare-manipulation-footprints.pdf) · [Labels and data card](data/labels/) · [Quick look: notebook](notebooks/explore.ipynb)

Chinese regulators publish every market-manipulation penalty, and most decisions say exactly what happened: which stock, when the position was built, when the price was pushed, when it was dumped, and how. This project turns those decisions into a dataset, measures what each phase looks like in daily market data, tests whether a model can flag manipulated stocks before regulators act, and checks whether that has any investment value.

## Key findings

- **The dataset.** 1,170 dated, phase-level labels on 704 stocks from 231 penalty decisions (2001–2026), extracted with an LLM under a fixed schema and checked against the source text: stock names found verbatim 99.7% of the time; a hand-checked random sample had the right stock 26/26 times and the right dates and phase 24/26.
- **Footprints.** Distribution is heavy selling on about 4× normal turnover. Pumps are wide intraday ranges and turnover surges. Accumulation is buying *while pushing the price up* (77% of accumulation windows rise), not the "sideways volume" pattern traders look for.
- **Detection.** Trained only on cases published before each test year, the model puts later-penalised stock-months in its top 100 at **2.23× the random rate** (2016–2020; 95% CI 1.60–3.17, resampling whole decisions), 2.38× after removing size effects. After accounting for model selection, about **1.8×** out of sample. It works for multi-day "control" schemes (2.71×). It does not detect one-day pumps, spoofing or scalping: 1.25×, CI 0.71–4.48.
- **Early warning.** Of 309 later-penalised schemes running in 2016–2020, 73 (24%) were in the model's top 100 at the end of a month in which they were active, against 46 (15%) expected by chance: 1.57× (CI 1.19–2.14); 37% of multi-day control schemes (21% by chance). The first flag came a median 4.7 years before the penalty was published.
- **Two signals in one score.** The part explained by known anomalies (reversal, lottery-like stocks, volatility, turnover, size) predicts crashes (3.45× the market's 3-month crash rate) but detects manipulation weakly (1.59×). The manipulation-specific remainder detects better (2.72×) and carries little crash information (1.21×).
- **Not an alpha source.** Buying the highest-scoring small caps loses 16.1% a year against their peers (Newey–West *t* = −7.3). Excluding them adds 0.90% a year (*t* = 3.7), but that gain disappears once known factors are removed.
- **The constraint is the label supply.** Penalties now arrive a median 4–5 years after a scheme ends, and most 2025 decisions no longer name the stock, so the labelled record effectively stops around 2020.

| What each phase looks like | Out-of-sample detection by year |
|---|---|
| ![footprints](report/figures/fig2_phase_footprints.png) | ![lift by year](report/figures/fig3_lift_by_year.png) |
| **Two signals inside one score** | **Following vs. avoiding** |
| ![decomposition](report/figures/fig4_decomposition.png) | ![tradability](report/figures/fig5_tradability.png) |

## What it is useful for

- **A risk screen.** The model's top 100 fall more than 30% within three months at 2.55× the market rate; dropping the top 10% from a small-cap portfolio trims next-month limit-down exposure from 7.0% to 6.5% of holdings (the dropped group: 11.8%).
- **Early warning** for surveillance and due diligence (above).
- **A labelled dataset** for intraday tests, better models or comparisons with other markets.

It is not a list of stocks to buy, short or accuse: with a hit rate of about 2%, a high score is a reason to look closer, never a finding.

## What is in this repository

```
data/labels/csrc_manipulation_phases.csv   the labels (CC BY 4.0), with a data card
data/reference/                            regulator channel IDs and stock-name history used to map names to codes
prompts/llm_phase_extraction.md            the extraction prompt and output schema
src/                                       the full pipeline (scraping -> labels -> features -> models -> evaluation)
results/                                   aggregate results (JSON) behind every number in the report
notebooks/explore.ipynb                    a quick tour: rebuilds the main tables and charts from the shipped files in seconds
report/                                    report source (XeLaTeX), figures, figure data and the PDF
minute/                                    optional intraday module (Wind 1-minute or BaoStock 5-minute bars)
docs/                                      project page for GitHub Pages (index.html, built by build_page.py)
tests/                                     unit tests for the metrics, footprint statistics, daily flags and labels
pipeline.sh                                runs the stages in order
```

## Method in brief

- **Labels.** All 5,191 penalty decisions of the CSRC and its 36 regional bureaus are filtered to the 283 that cite the Securities Law's manipulation articles. An LLM reads each one and returns stocks, phases (accumulate, pump, distribute, support, depress, or one overall window), exact dates, methods and an evidence quote. Names are mapped to codes with a dated name history, so a renamed company matches the right ticker.
- **Features.** Monthly cross-sectional percentiles from data available at each month-end:
  - price and volume;
  - shareholder counts;
  - appearances on the exchanges' Dragon-Tiger list (their daily list of unusual trades);
  - footprint proxies validated against the labels (turnover relative to the stock's own norm, intraday range, shadows, plunge-and-recovery days, high-volume down days, failed limit-ups and more).
- **Models.** LightGBM, retrained every year using only cases published before that year. The reported score averages three models.
- **Evaluation.**
  - Lift of the top 100 over the true base rate (under 1% of stock-months).
  - Confidence intervals from a bootstrap over whole decisions.
  - Every variant tried is reported (Table 1 in the report).
- **Tradability.** Monthly, equal-weighted portfolios against the same size band, net of 0.35% round-trip costs; Newey–West *t* and minimum detectable effects (MDE).

## Reproduce

```bash
git clone https://github.com/mingyang0601/ashare-manipulation-footprints.git
cd ashare-manipulation-footprints
pip install -r requirements.txt
./pipeline.sh decisions    # penalty decisions (~1-2 h, polite and resumable; attachments need LibreOffice + pdftotext)
./pipeline.sh labels       # case table and name resolution; RERUN_LLM=1 also re-runs the LLM pass (ANTHROPIC_API_KEY)
./pipeline.sh market       # daily bars 2007-2026, holders, Dragon-Tiger list, control data (~2-4 h)
./pipeline.sh features     # month-end features and the panel
./pipeline.sh detect       # footprints, models for every feature set, the reported ensemble
./pipeline.sh robustness   # intervals, variants, event stocks, label types, decomposition, tradability
./pipeline.sh figures      # figure data, figures and the project page; then: cd report && latexmk -xelatex main.tex
pytest -q
```

- Market data are downloaded from public quote services (through AKShare, Tencent, Sina and Eastmoney) and are not redistributed here. Set `ZHUANG_ROOT` to keep data and results outside the repository.
- The figures use the Inter font. The report compiles with XeLaTeX (Inter, plus Noto Sans CJK for one term).
- The labels were extracted with Anthropic Claude (Sonnet class) in November 2026. Re-running the extraction with another model or version can change individual labels.

## Responsible use

This project publishes methods, code, labels derived from public penalty decisions, and aggregate results.

- **No scores or lists for currently traded stocks.** At a 2% hit rate, such a list would mislabel the other 98%, and flagging listed companies as likely manipulated can mislead investors and damage reputations.
- **Being named is not wrongdoing.** A stock that appears in a penalty decision does not imply wrongdoing by the listed company, which is usually not a party to the case.
- **No personal names are stored.**
- **Nothing here is investment advice.**

## Limitations

- **Coverage.** Labels cover only schemes that were penalised and whose decisions name the stock, so measured precision is a lower bound and years after 2020 are incomplete.
- **Daily data only.** Wash trading and spoofing need order-level data. Monthly scoring misses schemes that start and end within a month.
- **Choices made after seeing results.** The reported ensemble was chosen after seeing 2016–2020 results; the selection check (2019–2020 vs. the median variant) bounds the effect. The phase profiles used in the by-phase tradability rows were defined from footprints measured on all years.

## Citation and license

Code: MIT (`LICENSE`). Labels and aggregate results: CC BY 4.0 (`DATA_LICENSE.md`). To cite, use `CITATION.cff`.

Mingyang (Alex) Chen, Emory University, 2026.
