"""Stock-month panel = price features + as-of shareholder-count and 龙虎榜 features + labels + forward outcomes."""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import os

import numpy as np
import pandas as pd

R = f"{REPO}/data/raw/mkt"
I = f"{REPO}/data/interim"
O = f"{REPO}/results"


def gdhs_table():
    fs = []
    for fp in glob.glob(f"{R}/gdhs/*.parquet"):
        df = pd.read_parquet(fp)
        df = df.rename(columns={"代码": "code", "股东户数-本次": "holders", "股东户数-增减比例": "hold_chg",
                                "股东户数统计截止日-本次": "asof", "公告日期": "ann"})
        fs.append(df[["code", "holders", "hold_chg", "asof", "ann"]])
    g = pd.concat(fs)
    g["code"] = g["code"].astype(str).str.zfill(6)
    g["ann"] = pd.to_datetime(g["ann"], errors="coerce")
    g["asof"] = pd.to_datetime(g["asof"], errors="coerce")
    g = g.dropna(subset=["ann", "asof"]).sort_values(["code", "asof", "ann"]).drop_duplicates(["code", "asof"], keep="last")
    g["hold_chg"] = pd.to_numeric(g["hold_chg"], errors="coerce")
    g["hold_chg_prev"] = g.groupby("code")["hold_chg"].shift(1)
    dec = (g["hold_chg"] < 0).astype(int)
    g["hold_dec_streak"] = dec.groupby((dec != dec.shift()).cumsum()).cumsum() * dec
    return g.sort_values("ann")


def lhb_table():
    fs = [pd.read_parquet(fp) for fp in glob.glob(f"{R}/lhb/*.parquet")]
    fs = [f for f in fs if len(f)]
    if not fs:
        return pd.DataFrame(columns=["code", "month", "n_lhb", "lhb_net"])
    l = pd.concat(fs)
    l["code"] = l["代码"].astype(str).str.zfill(6)
    l["day"] = pd.to_datetime(l["上榜日"])
    l["net"] = pd.to_numeric(l["龙虎榜净买额"], errors="coerce")
    l["mkt"] = pd.to_numeric(l["市场总成交额"], errors="coerce")
    l = l.drop_duplicates(["code", "day"])
    l["month"] = l["day"].dt.to_period("M").astype(str)
    m = l.groupby(["code", "month"]).agg(n_lhb=("day", "nunique"), net=("net", "sum"), mkt=("mkt", "sum")).reset_index()
    return m


def label_months():
    lab = pd.read_csv(os.environ.get("MANIP_LABELS", f"{O}/manip_labels.csv"), dtype={"code": str, "doc_id": str})
    phases = os.environ.get("PHASES")  # e.g. "拉抬,整体" to label only those phases (LLM label file)
    if phases and "phase" in lab:
        lab = lab[lab["phase"].isin(phases.split(","))]
    lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["start", "end"])
    n_per_doc = lab.groupby("doc_id")["code"].transform("nunique")
    # high-quality: stock-specific dates, or a single-stock case (whose case window is that stock's window)
    lab["hq"] = (lab["window_source"] != "case_window") | (n_per_doc == 1)
    rows = []
    for r in lab.itertuples(index=False):
        for p in pd.period_range(r.start[:7], r.end[:7], freq="M"):
            rows.append((r.code.zfill(6), str(p), r.published, r.doc_id, r.hq))
    lm = pd.DataFrame(rows, columns=["code", "month", "published", "doc_id", "hq"])
    return lm.groupby(["code", "month"]).agg(known=("published", "min"), n_cases=("doc_id", "nunique"),
                                              hq=("hq", "max")).reset_index()


def main():
    f = pd.read_parquet(f"{I}/features_monthly.parquet")
    f["me"] = pd.PeriodIndex(f["month"], freq="M").to_timestamp(how="end").normalize().astype("datetime64[ns]")
    # forward outcomes (computed from month-end closes; used only for evaluation, never as features)
    f = f.sort_values(["code", "month"])
    g = f.groupby("code")["close"]
    for h in (1, 3, 6):
        f[f"fwd{h}"] = g.shift(-h) / f["close"] - 1
    f["fwd_min3"] = pd.concat([g.shift(-k) for k in (1, 2, 3)], axis=1).min(axis=1) / f["close"] - 1

    gd = gdhs_table()
    gd["ann"] = gd["ann"].astype("datetime64[ns]")
    f = f.sort_values("me")
    f = pd.merge_asof(f, gd[["code", "ann", "hold_chg", "hold_chg_prev", "hold_dec_streak"]].rename(columns={"ann": "me"}),
                      on="me", by="code", direction="backward", tolerance=pd.Timedelta(days=200))
    lh = lhb_table()
    f = f.merge(lh, on=["code", "month"], how="left")
    f[["n_lhb", "net", "mkt"]] = f[["n_lhb", "net", "mkt"]].fillna(0)
    f = f.sort_values(["code", "month"])
    gg = f.groupby("code")
    f["n_lhb_3m"] = gg["n_lhb"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    f["lhb_net_3m"] = gg["net"].transform(lambda s: s.rolling(3, min_periods=1).sum()) / gg["mkt"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()).replace(0, np.nan)
    ctrl = f"{I}/control_monthly.parquet"
    if os.path.exists(ctrl) and os.environ.get("CTRL") == "1":
        f = f.merge(pd.read_parquet(ctrl), on=["code", "month"], how="left")
    lm = label_months()
    f = f.merge(lm, on=["code", "month"], how="left")
    f["y"] = f["known"].notna().astype(int)
    f["y_hq"] = (f["y"] == 1) & f["hq"].fillna(False).astype(bool)
    f["board"] = np.select([f["code"].str.startswith(("688", "689")), f["code"].str.startswith(("300", "301"))],
                           ["STAR", "ChiNext"], "Main")
    f.drop(columns=["net", "mkt"]).to_parquet(os.environ.get("PANEL_OUT", f"{I}/panel.parquet"))
    print("panel", f.shape, "positives", int(f["y"].sum()), "pos stocks", f.loc[f.y == 1, "code"].nunique())


if __name__ == "__main__":
    main()
