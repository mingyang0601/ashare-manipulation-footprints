# Data card: CSRC manipulation phase labels

`csrc_manipulation_phases.csv` lists the dated phases of stock-price manipulation schemes that Chinese regulators penalised, one row per phase window per stock per decision.

| | |
|---|---|
| Rows | 1,170 |
| Stocks | 704 A-share stocks |
| Decisions | 231 administrative penalty decisions of the China Securities Regulatory Commission (CSRC) and its regional bureaus |
| Decisions published | April 2001 to October 2026 |
| Scheme windows | October 1998 to April 2025 |
| Encoding | UTF-8 with a byte-order mark (opens directly in Excel) |
| License | CC BY 4.0 (see `DATA_LICENSE.md`); cite with `CITATION.cff` |

## Columns

| Column | Meaning |
|---|---|
| `doc_id` | ID of the decision on the CSRC website (the number in its URL) |
| `published` | Publication date of the decision |
| `issuer` | Issuing regulator: `csrc` (headquarters, 1,052 rows) or a regional bureau (`shanghai`, `guangdong`, `liaoning`, ...) |
| `code` | Six-digit A-share code |
| `name_in_doc` | Security name as written in the decision, which is the name at the time of the scheme |
| `phase` | Phase of the scheme, in the decision's own terms (table below) |
| `start`, `end` | First and last day of the window, as stated in the decision |
| `methods` | Trading methods the decision cites for this stock, separated by `\|` (table below) |
| `match` | How the name was resolved to a code (table below) |
| `window_source` | `llm_phase`: the decision gives dates for this phase (980 rows). `case_window`: it gives only the scheme's overall period, used here for this stock (190 rows) |
| `neeq` | Whether the security trades on the NEEQ (New Third Board); always `False` in this release |
| `url` | Link to the decision |

**`phase`**

| Value | English | Rows |
|---|---|---|
| 整体 | Overall window (the decision does not split the scheme into phases) | 694 |
| 拉抬 | Pump | 240 |
| 出货 | Distribute | 133 |
| 建仓 | Accumulate | 66 |
| 维持股价 | Support the price | 26 |
| 打压 | Depress the price | 11 |

**`methods`**

| Value | English | Rows citing it |
|---|---|---|
| 连续交易 | Continuous trading with concentrated capital or holdings | 792 |
| 虚假申报 | Spoofing (orders placed and cancelled) | 339 |
| 对倒/自买自卖 | Wash trading between controlled accounts | 319 |
| 尾市/开盘集合竞价 | Pushing the closing or opening auction | 232 |
| 封涨停 | Locking the limit-up price | 175 |
| 抢帽子 | Scalping: recommending a stock after buying it, then selling | 107 |
| 信息优势/内外勾结 | Information advantage or collusion with insiders | 17 |
| 跨市场 | Cross-market manipulation | 14 |
| 约定交易 | Prearranged trades | 2 |
| 蛊惑交易 | Inducing trades with misleading information | 1 |
| 其他 | Other | 129 |

**`match`**

| Value | Meaning | Rows |
|---|---|---|
| `unique` | The name matches exactly one listed security | 752 |
| `former_name` | Matched through the dated history of former names (`data/reference/former_name_map.json`) | 251 |
| `code_in_text` | The decision states the code | 100 |
| `em_suggest` | Resolved with Eastmoney's security search (`data/reference/em_suggest_map.json`) | 63 |
| `re-resolved_by_trading_dates` | The first match did not trade during the window; replaced by a candidate that did | 3 |
| `closest_of_2` | Two securities used the name; kept the one whose naming period is closest to the window | 1 |

## How it was built

1. All 5,191 administrative penalty decisions published by the CSRC and its 36 regional bureaus were downloaded, including scanned attachments converted to text (`src/download_*.py`).
2. Decisions citing the market-manipulation articles of the Securities Law were kept: Art. 55 of the 2019 law, Art. 77 of the 2005 law, Art. 71 of the 1998 law. That gives 283 decisions.
3. A language model (Anthropic Claude, Sonnet class, November 2026) read each decision with the prompt and schema in `prompts/llm_phase_extraction.md` and returned, for every manipulated security, its phases, exact dates, methods and a short evidence quote (`src/llm_extract.py`).
4. Names were resolved to codes with a dated history of security names (`src/name_map.py`, `src/resolve_*.py`), so a company renamed after the scheme maps to the right ticker. A match whose stock did not trade during the window was re-resolved, and securities outside the A-share market were dropped (`src/build_labels_llm.py`).

## Quality checks

Programmatic checks on all 1,184 extracted windows (234 decisions, before code resolution) found the stock name in the decision text 99.7% of the time, the start date 100% and the end date 99.0% (`results/label_audit_v5.json`).

A stratified random sample of 26 windows was read against the source by hand:

- the stock was right 26 of 26 times (Wilson 95% lower bound 0.87);
- the dates and the phase matched the text 24 of 26 times (95% CI 0.76–0.98).

The two date errors are windows drawn too wide: nine separate trading days merged into one four-month window, and one case-wide window assigned to a single stock. Errors of this kind dilute signal rather than create it.

## Known limitations

- **Only penalised schemes whose decisions name the stock.** Measured hit rates against these labels are lower bounds.
- **Publication lag.** Decisions published in 2023–24 came a median 4.3–4.6 years after the scheme ended, so the most recent schemes are the least complete. Since 2025 most decisions also stop naming the stock (4 of 16 manipulation decisions in 2025).
- **Window width.** Where a decision gives only an overall period (`window_source = case_window`), the window can be wider than the days actually traded.
- **Mixed scheme types.** The file includes multi-day control schemes and short schemes (scalping, spoofing, single-day pumps). `src/label_types_v5.py` splits them; the two behave very differently in daily data.
- **Model dependence.** Re-running the extraction with another model or version can change individual rows.

## What is not included

- No names of penalised individuals or firms, account details or penalty amounts.
- No evidence quotes: the model's quotes can contain personal names, so they are kept out of the public file. Every row links to its source decision.

## Responsible use

The decisions are public records of the Chinese government. A stock that appears in a decision does not imply wrongdoing by the listed company, which is usually not a party to the case. Do not use this file to label currently traded companies as manipulated.
