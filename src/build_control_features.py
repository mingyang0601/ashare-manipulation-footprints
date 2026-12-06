"""Monthly control/motive features, each available as of the month-end (no look-ahead).

top-10 float holders (as of announcement date):
  t10_person_n        individuals among the top-10 float holders
  t10_person_new      individuals newly entering the top-10 this quarter
  t10_person_multi    max number of stocks in which one of this stock's individual top-10 holders also sits
  t10_newperson_multi individuals newly entering here who also newly entered >=2 stocks that quarter
pledge:     pledge_ratio (%), pledge_chg6m
unlock:     unlock_next3m  (scheduled unlocks in the next ~3 months, % of float value)
placement:  placement_12m (private placement issued in the past 12 months), lockup_end_6m (placement lock-up ends
            within 6 months)
Holder names are used only in memory to count co-occurrence; nothing name-level is written out.
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import os

import numpy as np
import pandas as pd

C = f"{REPO}/data/raw/ctrl"
OUT = f"{REPO}/data/interim/control_monthly.parquet"
MONTHS = pd.period_range("2007-01", "2026-11", freq="M")


def num(s):
    return pd.to_numeric(s, errors="coerce")


def top10_features():
    rows = []
    for fp in sorted(glob.glob(f"{C}/top10/*.parquet")):
        d = pd.read_parquet(fp)
        if d.empty:
            continue
        d = d.rename(columns={"股东名称": "holder", "股东类型": "htype", "股票代码": "code", "期末持股-持股变动": "chg",
                              "公告日": "ann"})
        d["code"] = d["code"].astype(str).str.zfill(6)
        d = d[d["code"].str[:2].isin(["60", "68", "00", "30"])]
        person = d[d["htype"].astype(str).str.contains("个人")]
        n_stocks = person.groupby("holder")["code"].nunique()
        new = person[person["chg"].astype(str).str.contains("新进")]
        n_new = new.groupby("holder")["code"].nunique()
        person = person.assign(multi=person["holder"].map(n_stocks))
        new = new.assign(multi_new=new["holder"].map(n_new))
        g = d.groupby("code").agg(ann=("ann", "max"))
        g["t10_person_n"] = person.groupby("code")["holder"].nunique()
        g["t10_person_new"] = new.groupby("code")["holder"].nunique()
        g["t10_person_multi"] = person.groupby("code")["multi"].max()
        g["t10_newperson_multi"] = new[new["multi_new"] >= 2].groupby("code")["holder"].nunique()
        g = g.fillna({"t10_person_n": 0, "t10_person_new": 0, "t10_person_multi": 0, "t10_newperson_multi": 0})
        g["period"] = os.path.basename(fp)[:8]
        rows.append(g.reset_index())
    t = pd.concat(rows, ignore_index=True)
    t["ann"] = pd.to_datetime(t["ann"], errors="coerce")
    return t.dropna(subset=["ann"]).sort_values("ann")


def asof_month_grid(t, cols, date_col):
    """For each code and month-end, take the latest row whose date_col <= month-end (within 200 days)."""
    grid = pd.DataFrame([(c, m) for c in t["code"].unique() for m in MONTHS], columns=["code", "per"])
    grid["me"] = grid["per"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
    grid = grid.sort_values("me")
    t = t.rename(columns={date_col: "me"}).astype({"me": "datetime64[ns]"})
    m = pd.merge_asof(grid, t[["code", "me"] + cols].sort_values("me"), on="me", by="code",
                      direction="backward", tolerance=pd.Timedelta(days=200))
    m["month"] = m["per"].astype(str)
    return m[["code", "month"] + cols]


def pledge_features():
    fs = []
    for fp in glob.glob(f"{C}/pledge/*.parquet"):
        d = pd.read_parquet(fp)
        if d.empty:
            continue
        fs.append(pd.DataFrame({"code": d["股票代码"].astype(str).str.zfill(6),
                                "month": pd.to_datetime(d["交易日期"]).dt.to_period("M").astype(str),
                                "pledge_ratio": num(d["质押比例"])}))
    if not fs:
        return pd.DataFrame(columns=["code", "month", "pledge_ratio", "pledge_chg6m"])
    p = pd.concat(fs).drop_duplicates(["code", "month"]).sort_values(["code", "month"])
    p["pledge_chg6m"] = p.groupby("code")["pledge_ratio"].diff(6)
    return p


def unlock_features(codes):
    fs = [pd.read_parquet(fp) for fp in glob.glob(f"{C}/unlock/*.parquet")]
    fs = [f for f in fs if len(f)]
    if not fs:
        return pd.DataFrame(columns=["code", "month", "unlock_next3m"])
    u = pd.concat(fs)
    u = pd.DataFrame({"code": u["股票代码"].astype(str).str.zfill(6), "day": pd.to_datetime(u["解禁时间"], errors="coerce"),
                      "pct": num(u["占解禁前流通市值比例"])}).dropna(subset=["day"])
    out = []
    for m in MONTHS:
        me = m.to_timestamp(how="end").normalize()
        w = u[(u["day"] > me) & (u["day"] <= me + pd.Timedelta(days=92))]
        s = w.groupby("code")["pct"].sum()
        out.append(pd.DataFrame({"code": s.index, "month": str(m), "unlock_next3m": s.values}))
    return pd.concat(out, ignore_index=True)


def placement_features():
    fp = f"{C}/placement.parquet"
    if not os.path.exists(fp):
        return pd.DataFrame(columns=["code", "month", "placement_12m", "lockup_end_6m"])
    d = pd.read_parquet(fp)
    d = d[d["发行方式"].astype(str).str.contains("定向")]
    d = pd.DataFrame({"code": d["股票代码"].astype(str).str.zfill(6), "day": pd.to_datetime(d["发行日期"], errors="coerce"),
                      "lock": d["锁定期"].astype(str)}).dropna(subset=["day"])
    yrs = d["lock"].str.extract(r"(\d+)")[0].astype(float).fillna(1.0)
    yrs = np.where(d["lock"].str.contains("月"), yrs / 12, yrs)
    d["lock_end"] = d["day"] + pd.to_timedelta(np.asarray(yrs) * 365, unit="D")
    out = []
    for m in MONTHS:
        me = m.to_timestamp(how="end").normalize()
        a = d[(d["day"] <= me) & (d["day"] > me - pd.Timedelta(days=365))]["code"].unique()
        b = d[(d["day"] <= me) & (d["lock_end"] > me) & (d["lock_end"] <= me + pd.Timedelta(days=183))]["code"].unique()
        codes = set(a) | set(b)
        out.append(pd.DataFrame({"code": list(codes), "month": str(m),
                                 "placement_12m": [c in set(a) for c in codes],
                                 "lockup_end_6m": [c in set(b) for c in codes]}))
    return pd.concat(out, ignore_index=True)


def main():
    t = top10_features()
    tm = asof_month_grid(t, ["t10_person_n", "t10_person_new", "t10_person_multi", "t10_newperson_multi"], "ann")
    pl = pledge_features()
    un = unlock_features(tm["code"].unique())
    pc = placement_features()
    f = tm.merge(pl, on=["code", "month"], how="outer").merge(un, on=["code", "month"], how="left") \
          .merge(pc, on=["code", "month"], how="left")
    f["unlock_next3m"] = f["unlock_next3m"].fillna(0)
    f[["placement_12m", "lockup_end_6m"]] = f[["placement_12m", "lockup_end_6m"]].fillna(False).astype(float)
    f.to_parquet(OUT)
    print("control features", f.shape, "| non-null:", f.notna().mean().round(2).to_dict())


if __name__ == "__main__":
    main()
