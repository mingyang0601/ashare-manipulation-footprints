"""Report figures (vector PDF + PNG). Palette and mark specs follow the house data-viz method:
categorical slots blue/orange/aqua, diverging blue<->red with a gray midpoint, 2px lines, hairline grid, text in ink tokens."""
from paths import LABELS, REPO  # noqa: E402,F401
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
FD, FG, O = f"{REPO}/report/figdata", f"{REPO}/report/figures", f"{REPO}/results"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW, RED, GRAYMID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#f0efec"
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "semibold",
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(f"{FG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FG}/{name}.png", bbox_inches="tight")
    plt.close(fig)


ci = json.load(open(f"{O}/ci_final.json"))

# F1 case study (public CSRC decision, published 2022-03-24)
d = pd.read_csv(f"{FD}/case_603031.csv", parse_dates=["date"])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08})
phases = [("Accumulate", "2018-07-25", "2018-10-11", BLUE), ("Pump", "2018-10-12", "2018-10-29", ORANGE),
          ("Distribute", "2018-10-30", "2018-11-01", AQUA)]
for ax in (a1, a2):
    for lab, s, e, c in phases:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e) + pd.Timedelta(hours=20), color=c, alpha=0.11, lw=0)
a1.plot(d["date"], d["close_rebased"], color=INK, lw=1.6)
a1.set_ylabel("Price (15 Jun 2018 = 100)")
ymax = d["close_rebased"].max()
for lab, s, e, c in phases:
    mid = pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2
    a1.text(mid if lab != "Distribute" else pd.Timestamp(e) + pd.Timedelta(days=2), ymax * 1.06, lab, ha="center" if lab != "Distribute" else "left",
            va="bottom", fontsize=8.5, color=INK2, fontweight="medium")
a1.set_ylim(d["close_rebased"].min() * 0.92, ymax * 1.16)
a2.bar(d["date"], d["turnover"] * 100, width=0.8, color=MUTED, lw=0)
a2.set_ylabel("Turnover (%)")
a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
a1.set_title("Case study: the three phases of one penalised scheme (603031.SH, 2018)")
save(fig, "fig1_case_study")

# F2 phase footprints heatmap
fp = pd.read_csv(f"{FD}/phase_footprints.csv")
order_m = ["Window return", "Turnover vs own norm", "Intraday range", "Lower shadow", "Intraday plunge & recovery",
           "High-volume down days", "Upper shadow", "Sideways volume (turnover / range)", "Limit-up days", "Volume spike, flat price"]
order_p = ["Accumulate", "Pump", "Distribute", "Support"]
M = fp.pivot(index="metric", columns="phase", values="pct").loc[order_m, order_p]
LO = fp.pivot(index="metric", columns="phase", values="lo").loc[order_m, order_p]
HI = fp.pivot(index="metric", columns="phase", values="hi").loc[order_m, order_p]
n = fp.groupby("phase")["n"].first()
cmap = LinearSegmentedColormap.from_list("div", [BLUE, GRAYMID, RED])
fig, ax = plt.subplots(figsize=(6.2, 4.3))
ax.grid(False)
im = ax.imshow(M.values, cmap=cmap, vmin=0.15, vmax=0.85, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v, sig = M.values[i, j], (LO.values[i, j] > 0.5) or (HI.values[i, j] < 0.5)
        dark = abs(v - 0.5) > 0.27
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK,
                fontweight="bold" if sig else "normal")
ax.set_xticks(range(4), [f"{p}\n({n[p]} windows)" for p in order_p])
ax.set_yticks(range(len(order_m)), order_m)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0.2, 0.35, 0.5, 0.65, 0.8])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7.5, length=0)
cb.set_label("Percentile vs same-size peers (0.5 = no difference)", fontsize=7.5, color=INK2)
ax.set_title("Footprints of each phase in daily data")
save(fig, "fig2_phase_footprints")

# F3 lift by year
by = pd.DataFrame(ci["by_year"]).T
by.index = by.index.astype(int)
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.axvspan(2020.5, 2022.5, color=GRAYMID, lw=0)
ax.text(2021.0, 5.0, "labels still\nincomplete", ha="center", fontsize=7.5, color=INK2)
ax.axhline(1, color=INK2, lw=0.8)
ax.text(2016.5, 0.85, "random = 1", fontsize=7.5, color=INK2, ha="left", va="top")
ax.vlines(by.index, by["lo"], by["hi"], color=BLUE, lw=2)
ax.scatter(by.index, by["lift"], s=42, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
for y, r in by.iterrows():
    ax.text(y + 0.12, r["lift"], f"{r['lift']:.1f}\u00d7", va="center", fontsize=8, color=INK)
    ax.text(y, -0.95, f"{int(r['hits'])}/{r['expected']:.0f}", ha="center", fontsize=7, color=MUTED)
ax.set_xlabel("Below each point: penalised stock-months in the top 100 / expected at random", fontsize=7.5, color=MUTED)
ax.set_ylim(-1.3, 10)
ax.set_yticks([0, 1, 2, 4, 6, 8, 10])
ax.set_xlim(2015.4, 2022.6)
ax.set_ylabel("Lift (top 100 vs random)")
ax.set_title("Out-of-sample detection by year (95% CI, decision-cluster bootstrap)")
ax.text(2022.08, 9.55, "to 17.1", fontsize=7, color=INK2, ha="left")
save(fig, "fig3_lift_by_year")

# F4 decomposition: two small multiples
parts = [("Full score", ci["headline"]["2016-2020"], 2.55), ("Known-factor part", ci["fitted"]["2016-2020"], 3.45),
         ("Manipulation-specific part", ci["resid"]["2016-2020"], 1.21)]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True, gridspec_kw={"wspace": 0.12})
ys = np.arange(3)[::-1]
cols = [BLUE, AQUA, ORANGE]  # one colour per entity, shared with fig5: full score, known-factor part, manipulation-specific part
for yv, (nm, r, cr), c in zip(ys, parts, cols):
    b1.hlines(yv, r["lo"], r["hi"], color=c, lw=2)
    b1.scatter([r["lift"]], [yv], s=42, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    b1.text(r["hi"] + 0.08, yv, f"{r['lift']:.2f}\u00d7", va="center", fontsize=8, color=INK)
    b2.barh(yv, cr, height=0.38, color=c, lw=0)
    b2.text(cr + 0.06, yv, f"{cr:.2f}\u00d7", va="center", fontsize=8, color=INK)
b1.axvline(1, color=INK2, lw=0.8)
b2.axvline(1, color=INK2, lw=0.8)
b1.set_yticks(ys, [p[0] for p in parts])
b1.set_xlim(0.5, 4.2)
b2.set_xlim(0, 4.2)
b1.set_xlabel("Detection lift, 2016-2020 (95% CI)")
b2.set_xlabel("3-month crash rate vs market")
b1.set_title("Finds penalised stocks")
b2.set_title("Predicts crashes")
b1.tick_params(axis="y", length=0)
save(fig, "fig4_decomposition")

# F5 tradability: two panels, cumulative excess vs the small-cap band
st = pd.read_csv(f"{FD}/strategy_small_monthly.csv")
st["date"] = pd.PeriodIndex(st["month"], freq="M").to_timestamp(how="end") + pd.offsets.MonthEnd(1)
cum = lambda x: ((1 + x).cumprod() - 1) * 100  # noqa: E731
fig, (c1, c2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.3})
c1.plot(st["date"], cum(st["buy_top10"]), color=BLUE, lw=1.8)
c1.axhline(0, color=INK2, lw=0.8)
c1.set_title("Following: buy the top 10%")
c1.set_ylabel("Cumulative excess vs band (%)")
c1.text(st["date"].iloc[-1], cum(st["buy_top10"]).iloc[-1] + 4, f"{cum(st['buy_top10']).iloc[-1]:.0f}%".replace("-", "\u2212"), ha="right", va="bottom", fontsize=8, color=INK)
c2.plot(st["date"], cum(st["exclude_top10"]), color=BLUE, lw=1.8, label="Exclude by full score")
c2.plot(st["date"], cum(st["exclude_top10_resid"]), color=ORANGE, lw=1.8, label="Exclude by manipulation-specific part")
c2.axhline(0, color=INK2, lw=0.8)
c2.set_title("Avoiding: exclude the top 10%")
c2.legend(fontsize=7, loc="upper left", handlelength=1.5, borderaxespad=0.3)
c2.set_ylim(-8.5, 17)  # head-room so the legend sits above the lines
for col in ("exclude_top10", "exclude_top10_resid"):
    v = cum(st[col]).iloc[-1]
    c2.text(st["date"].iloc[-1], v, f" {v:+.1f}%".replace("-", "\u2212"), va="center", fontsize=8, color=INK)
for ax in (c1, c2):
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(3))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
save(fig, "fig5_tradability")

# F6 label lag
lag = pd.read_csv(f"{FD}/label_lag.csv")
lag = lag[(lag["pub_year"] >= 2015) & (lag["pub_year"] <= 2024)]
fig, ax = plt.subplots(figsize=(6.2, 2.4))
ax.vlines(lag["pub_year"], lag["q25"], lag["q75"], color=BLUE, lw=2)
ax.scatter(lag["pub_year"], lag["median_lag"], s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
for _, r in lag.iterrows():
    ax.text(r["pub_year"], r["q75"] + 0.25, f"n={int(r['n'])}", ha="center", fontsize=7, color=MUTED)
ax.set_ylabel("Years from end of scheme\nto published decision")
ax.set_xticks(lag["pub_year"])
ax.set_ylim(0, 7)
ax.set_title("Penalties are arriving later (median lag and interquartile range, by year published)")
save(fig, "fig6_label_lag")
print("ok")
