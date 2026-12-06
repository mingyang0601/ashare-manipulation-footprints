# Optional: intraday data

Daily bars cannot show wash trades, spoofing or how long a limit-up was held. This folder has two optional routes to
minute data; neither is used in the report.

| Source | Script | Notes |
|---|---|---|
| Wind terminal (1-minute bars) | `wind_pull.py`, then `wind_features.py` | Needs a Wind account **with the Python/API entitlement** (`w.start()` returns error `-40520005`, "no permission", without it). Raw minute bars stay on your machine; `wind_features.py` writes daily features only (no prices). |
| BaoStock (free 5-minute bars) | `baostock_probe.py` | In November 2026 a probe found no 5-minute bars for June 2019 and full coverage from June 2021, so it covers only a handful of labelled windows. |

`wind_features.py` computes, per stock-day: share of the day's gain made in the last 30 minutes, the first-5-minute
move, the opening gap, minutes with a volume spike but no price change, pump-and-revert episodes, volume concentration,
minutes at the limit-up price and how often the limit was broken.

Pre-registered use (in the project notes): compare these features in penalised windows that cite closing-auction
pumping, wash trading or limit-up locking against three same-size controls per window; run a test only if at least
30 labelled windows are covered.
