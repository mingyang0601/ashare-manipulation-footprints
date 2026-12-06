"""Do the daily '手法' proxies actually light up inside the phases the CSRC decisions describe?

For every LLM-extracted phase window (建仓/拉抬/出货/维持股价/整体) of a penalised stock, compute window statistics for
ALL stocks over exactly the same trading days, then the penalised stock's percentile within its float-cap decile
(stocks listed >=120 trading days, traded on >=half of the window days). Under "no signal" the mean percentile is 0.5.
CIs: bootstrap over decisions (doc_id clusters).
Also: rows whose decision cites a given method (对倒 / 封涨停 / 尾市) vs rows that do not.
Outputs: data/out/tactics_validation.json, data/interim/tactics_validation_rows.parquet
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json

import numpy as np
import pandas as pd

W = f"{REPO}/data/interim/wide"
I = f"{REPO}/data/interim"
O = f"{REPO}/results"
FLAGS = ["lu", "ld", "zhaban", "closehigh", "flatvol", "heavydown", "gapfade", "shake"]
MEANS = ["relturn", "amp", "ushadow", "lshadow"]
STATS = ["ret_w", "range_w", "turn_w", "absorb_w"] + MEANS + FLAGS
CN = {"ret_w": "区间涨跌幅", "range_w": "区间振幅(最高-最低)", "turn_w": "区间累计换手", "absorb_w": "换手/振幅(吸筹型放量)",
      "relturn": "换手相对自身常态", "amp": "日内振幅", "ushadow": "上影线", "lshadow": "下影线", "lu": "涨停天数占比",
      "ld": "跌停天数占比", "zhaban": "炸板天数占比", "closehigh": "收在最高价附近的上涨日占比",
      "flatvol": "放量滞涨日占比(对倒代理)", "heavydown": "放量下跌日占比", "gapfade": "高开低走日占比",
      "shake": "盘中深砸收回日占比(洗盘代理)"}


def load():
    dates = pd.DatetimeIndex(np.load(f"{W}/dates.npy"))
    codes = np.load(f"{W}/codes.npy")
    m = {v: np.load(f"{W}/{v}.npy").astype("float32") for v in ["close", "high", "low", "turnover"] + MEANS + FLAGS}
    return dates, codes, m


def size_table(codes):
    f = pd.read_parquet(f"{I}/features_monthly.parquet", columns=["code", "month", "log_fmcap"])
    t = f.pivot(index="month", columns="code", values="log_fmcap").reindex(columns=codes)
    return t


def window_stats(m, i0, i1):
    sl = slice(i0, i1 + 1)
    close = m["close"][sl]
    traded = ~np.isnan(close)
    pre_blk = m["close"][max(0, i0 - 5):i0]
    pre = pd.DataFrame(pre_blk).ffill().values[-1] if len(pre_blk) else np.full(close.shape[1], np.nan)
    last = pd.DataFrame(close).ffill().values[-1]
    with np.errstate(all="ignore"):
        s = {"ret_w": last / pre - 1,
             "range_w": (np.nanmax(m["high"][sl], 0) - np.nanmin(m["low"][sl], 0)) / pre,
             "turn_w": np.nansum(m["turnover"][sl], 0)}
        s["absorb_w"] = s["turn_w"] / np.maximum(s["range_w"], 0.05)
        for v in MEANS + FLAGS:
            s[v] = np.nanmean(m[v][sl], 0)
    return s, traded.sum(0)


def main():
    dates, codes, m = load()
    pos = {c: i for i, c in enumerate(codes)}
    first = np.argmax(~np.isnan(m["close"]), axis=0)
    sz = size_table(codes)
    lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
    lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["start", "end"]).copy()
    lab["code"] = lab["code"].str.zfill(6)
    rows = []
    cache = {}
    for r in lab.itertuples(index=False):
        if r.code not in pos:
            continue
        i0 = dates.searchsorted(pd.Timestamp(r.start))
        i1 = dates.searchsorted(pd.Timestamp(r.end), side="right") - 1
        if i1 < i0 or i0 < 130:
            continue
        key = (i0, i1)
        if key not in cache:
            s, cnt = window_stats(m, i0, i1)
            pm = str((dates[i0] - pd.offsets.MonthEnd(1)).to_period("M"))
            size = sz.loc[pm].values if pm in sz.index else np.full(len(codes), np.nan)
            n = i1 - i0 + 1
            elig = (cnt >= max(1, 0.5 * n)) & (first <= i0 - 120) & ~np.isnan(size)
            dec = np.full(len(codes), -1)
            dec[elig] = pd.qcut(pd.Series(size[elig]).rank(method="first"), 10, labels=False).values
            cache[key] = (s, elig, dec)
        s, elig, dec = cache[key]
        j = pos[r.code]
        if not elig[j]:
            continue
        grp = elig & (dec == dec[j])
        row = {"doc_id": r.doc_id, "code": r.code, "phase": r.phase, "methods": r.methods, "start": r.start,
               "end": r.end, "n_days": i1 - i0 + 1, "n_peers": int(grp.sum())}
        for k in STATS:
            v = s[k][grp]
            x = s[k][j]
            if np.isnan(x):
                row[k] = np.nan
                continue
            v = v[~np.isnan(v)]
            row[k] = ((v < x).sum() + 0.5 * (v == x).sum()) / len(v)  # mid-rank percentile within size decile
            row[k + "_raw"] = float(x)
            row[k + "_peer_med"] = float(np.median(v))
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_parquet(f"{I}/tactics_validation_rows.parquet")

    rng = np.random.default_rng(0)

    def summarize(g):
        out = {}
        docs = g["doc_id"].unique()
        by_doc = {d: g[g["doc_id"] == d] for d in docs}
        for k in STATS:
            x = g[k].dropna()
            if len(x) < 5:
                continue
            bs = []
            for _ in range(500):
                pick = rng.choice(docs, len(docs))
                bs.append(pd.concat([by_doc[d][k] for d in pick]).mean())
            out[k] = {"mean_pct": round(float(x.mean()), 3), "ci95": [round(float(np.nanpercentile(bs, 2.5)), 3),
                                                                       round(float(np.nanpercentile(bs, 97.5)), 3)],
                      "share_top20": round(float((x >= 0.8).mean()), 3), "n": int(len(x)),
                      "median_raw": round(float(g[k + "_raw"].median()), 4),
                      "median_peer": round(float(g[k + "_peer_med"].median()), 4)}
        return out

    res = {"note": "percentile of the penalised stock within its float-cap decile over the same trading days; 0.5 = no signal",
           "names": CN, "by_phase": {}, "by_method": {}}
    for ph, g in t.groupby("phase"):
        if len(g) >= 10:
            res["by_phase"][ph] = {"n_rows": int(len(g)), "n_docs": int(g["doc_id"].nunique()), "stats": summarize(g)}
    for meth, key in (("对倒/自买自卖", "对倒"), ("封涨停", "封涨停"), ("尾市/开盘集合竞价", "尾市"), ("虚假申报", "虚假申报")):
        has = t["methods"].fillna("").str.contains(meth, regex=False)
        res["by_method"][key] = {"with": {"n_rows": int(has.sum()), "stats": summarize(t[has])},
                                 "without": {"n_rows": int((~has).sum()), "stats": summarize(t[~has])}}
    json.dump(res, open(f"{O}/tactics_validation.json", "w"), ensure_ascii=False, indent=1)
    show = pd.DataFrame({ph: {CN[k]: f"{v['mean_pct']:.2f} [{v['ci95'][0]:.2f},{v['ci95'][1]:.2f}]"
                              for k, v in d["stats"].items()} for ph, d in res["by_phase"].items()})
    print(show.to_string())
    for key, d in res["by_method"].items():
        a, b = d["with"]["stats"], d["without"]["stats"]
        print(key, d["with"]["n_rows"], "vs", d["without"]["n_rows"],
              {CN[k]: (a[k]["mean_pct"], b[k]["mean_pct"]) for k in ("flatvol", "relturn", "lu", "zhaban", "closehigh", "amp")
               if k in a and k in b})


if __name__ == "__main__":
    main()
