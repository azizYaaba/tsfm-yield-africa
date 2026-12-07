"""Publication figures for the TSFM benchmark .

Reads out/*.parquet + out/*.json, writes figures/*.pdf (vector,
Okabe-Ito palette, colorblind-safe). Entity -> color is FIXED across all
figures. Sized for AAAI columns: single column ~3.3in, double ~7.0in, with
fonts that print at >=6.5pt after inclusion.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

# Okabe-Ito, one color per model entity everywhere
C = {
    "clim": "#444444",
    "naive": "#888888",
    "ses": "#0072B2",            # blue
    "gbm": "#E69F00",            # orange
    "chronos_bolt": "#009E73",   # green (whole bolt family)
    "chronos2": "#CC79A7",       # purple
    "moirai": "#D55E00",         # vermillion (both moirai generations)
    "timesfm25": "#56B4E9",      # sky
}
LBL = {
    "clim": "Climatology", "naive": "Naive", "ses": "SES (local)",
    "gbm": "GBM (global)", "chronos": "Chronos-Bolt small",
    "chronos_base": "Chronos-Bolt base", "chronos2": "Chronos-2",
    "moirai2_small": "Moirai-2", "timesfm25": "TimesFM-2.5",
    "bolt_ft": "Bolt small, fine-tuned",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.color": "#E4E4E4", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "pdf.fonttype": 42,
})

res = pd.read_parquet(OUT / "predictions_all.parquet")
clim_abs = (res["clim"] - res["y_true"]).abs()


def rel_mae(m):
    e = (res[m] - res["y_true"]).abs()
    return float(e.sum() / clim_abs.sum())


def rel_crps(m):
    return float(res[f"crps_{m}"].sum() / res["crps_clim"].sum())


# ================================================================ fig 1: main comparison
# Dot plot with leader lines, group separators, Theta reference, fine-tuned row.
groups = [
    ("Specialized", ["naive", "ses", "gbm"]),
    ("Zero-shot TSFM", ["chronos", "chronos_base", "chronos2",
                        "moirai2_small", "timesfm25"]),
    ("Adapted", ["bolt_ft"]),
]
col = {"chronos": C["chronos_bolt"], "chronos_base": C["chronos_bolt"],
       "bolt_ft": C["chronos_bolt"], "moirai2_small": C["moirai"]}
col = {m: col.get(m, C.get(m, "#333333"))
       for _, ms in groups for m in ms}
tsfm_like = {"chronos", "chronos_base", "chronos2", "moirai2_small",
             "timesfm25", "bolt_ft"}

order, seps, group_ypos = [], [], {}
y = 0
for gname, ms in groups:
    group_ypos[gname] = []
    for m in ms:
        order.append(m)
        group_ypos[gname].append(y)
        y += 1
    seps.append(y - 0.5)
seps = seps[:-1]
ypos = -np.arange(len(order), dtype=float)

ci = json.loads((OUT / "fig_main_ci.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
theta_val = rel_mae("theta")
gbm_crps = rel_crps("gbm")
# per-panel x-window (truncated to the data + whiskers; different metrics)
for ax, fn, title, key, xlo, xhi, refval, reflab in [
        (axes[0], rel_mae, "Point accuracy (relMAE)", "relMAE", 0.60, 0.77,
         theta_val, "Theta\n(best local)"),
        (axes[1], rel_crps, "Probabilistic accuracy (relCRPS)", "relCRPS",
         0.61, 0.83, gbm_crps, "GBM\n(best global)")]:
    for yy, m in zip(ypos, order):
        v = ci[m][key]
        lo, hi = ci[m][key + "_lo"], ci[m][key + "_hi"]
        ax.plot([xlo, v], [yy, yy], color="#DDDDDD", lw=0.6, zorder=1)
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none",
                    ecolor=col[m], elinewidth=0.9, capsize=1.8,
                    capthick=0.9, alpha=0.7, zorder=2)
        big = m in tsfm_like
        marker = "D" if m == "bolt_ft" else "o"
        ax.plot([v], [yy], marker, ms=6.5 if big else 5.5, color=col[m],
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(hi + 0.005, yy, f"{v:.3f}", ha="left", va="center",
                fontsize=6.8, color="#333333", zorder=4)
    for s in seps:
        ax.axhline(-s, color="#BBBBBB", lw=0.6, ls=(0, (1, 2)))
    ax.axvline(refval, color=C["clim"], lw=0.8, ls="--", zorder=2)
    ax.text(refval, 0.62, reflab, fontsize=6.5, color=C["clim"],
            ha="center", va="bottom", linespacing=1.1)
    ax.set_title(title, pad=14)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ypos[-1] - 0.7, 0.85)
    ax.grid(visible=False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels([LBL[m] for m in order])
for lab, m in zip(axes[0].get_yticklabels(), order):
    if m in tsfm_like:
        lab.set_fontweight("bold")
fig.tight_layout()
fig.savefig(FIG / "fig_main.pdf", bbox_inches="tight")
plt.close(fig)

# ================================================================ fig 2: scale, two families
moirai11 = json.loads((OUT / "aaai_moirai11.json").read_text())
bolt_sizes = {"chronos_tiny": 9, "chronos_mini": 21, "chronos": 48,
              "chronos_base": 205}
m11_sizes = {"moirai11_small": 14, "moirai11_base": 91, "moirai11_large": 311}

fig, ax = plt.subplots(figsize=(3.3, 2.5))
xb = list(bolt_sizes.values())
yb = [rel_mae(m) for m in bolt_sizes]
ax.plot(xb, yb, "o-", color=C["chronos_bolt"], lw=1.7, ms=5.5, zorder=3)
ax.annotate("Chronos-Bolt", (xb[-1], yb[-1]), xytext=(7, 0),
            textcoords="offset points", ha="left", va="center", fontsize=7.5,
            color=C["chronos_bolt"], fontweight="bold")
xm = list(m11_sizes.values())
ym = [moirai11[f"relMAE_{m}"] for m in m11_sizes]
ax.plot(xm, ym, "s--", color=C["moirai"], lw=1.5, ms=5, zorder=3)
ax.annotate("Moirai-1.1", (xm[-1], ym[-1]), xytext=(0, 7),
            textcoords="offset points", ha="right", fontsize=7.5,
            color=C["moirai"], fontweight="bold")
# reference: best specialized (Theta)
ax.axhline(rel_mae("theta"), color=C["clim"], lw=0.8, ls=":")
ax.text(115, rel_mae("theta") - 0.0012, "Theta (best local)", fontsize=6.5,
        color=C["clim"], ha="left", va="top")
# Moirai-2.0 small point for the generation contrast
m2 = rel_mae("moirai2_small")
ax.plot([28], [m2], "^", ms=6, color=C["moirai"], zorder=4,
        markeredgecolor="white", markeredgewidth=0.6)
ax.annotate("Moirai-2", (28, m2), xytext=(4, -10),
            textcoords="offset points", fontsize=7, color=C["moirai"])
ax.set_xscale("log")
ax.set_xlim(7.5, 560)
ax.set_xticks([9, 21, 48, 91, 205, 311])
ax.set_xticklabels(["9M", "21M", "48M", "91M", "205M", "311M"], fontsize=6.3)
ax.minorticks_off()
ax.set_xlabel("Parameters")
ax.set_ylabel("relMAE vs. climatology")
fig.tight_layout()
fig.savefig(FIG / "fig_scale.pdf", bbox_inches="tight")
plt.close(fig)

# ================================================================ fig 3: horizon curve
hor = pd.read_parquet(OUT / "predictions_horizon.parquet")
extras = json.loads((OUT / "revision_extras.json").read_text())
h45 = json.loads((OUT / "aaai_h45.json").read_text())
HS = [1, 2, 3, 4, 5]

fig, ax = plt.subplots(figsize=(3.3, 2.5))
dy = {"naive": -0.016, "ses": 0.0, "gbm": 0.0, "chronos": 0.010}
for m, key in [("naive", "naive"), ("ses", "ses"), ("gbm", "gbm"),
               ("chronos", "chronos_bolt")]:
    ys = []
    for h in HS:
        sub = hor[hor["h"] == h]
        e = (sub[m] - sub["y_true"]).abs()
        ys.append(float(e.sum() / (sub["clim"] - sub["y_true"]).abs().sum()))
    ax.plot(HS, ys, "o-", color=C[key], lw=1.6, ms=4.5, zorder=3)
    ax.text(HS[-1] + 0.1, ys[-1] + dy.get(m, 0),
            LBL[m] if m != "chronos" else "Bolt small",
            fontsize=7, color=C[key], va="center")
base_h1 = rel_mae("chronos_base")
ys = [base_h1, extras["relMAE_base_h2"], extras["relMAE_base_h3"],
      h45["relMAE_chronos_base_h4"], h45["relMAE_chronos_base_h5"]]
ax.plot(HS, ys, "o--", color=C["chronos_bolt"], lw=1.4, ms=4, alpha=0.75,
        zorder=3)
ax.text(HS[-1] + 0.1, ys[-1] + 0.014, "Bolt base", fontsize=7,
        color=C["chronos_bolt"], va="center", alpha=0.9)
ax.set_xticks(HS)
ax.set_xlim(0.85, 6.05)
ax.set_xlabel("Forecast horizon (years ahead)")
ax.set_ylabel("relMAE vs. climatology")
fig.tight_layout()
fig.savefig(FIG / "fig_horizon.pdf", bbox_inches="tight")
plt.close(fig)

# ================================================================ fig 4: bad-year ROC
from sklearn.metrics import roc_auc_score, roc_curve

from run_bench import QUANTILES, load_series, test_points

series, _ = load_series()
points = test_points(series)
thr = np.array([np.percentile(series[k][1][series[k][0] < y_], 20)
                for k, y_, _ in points])
badv = (res["y_true"].to_numpy() < thr).astype(int)
qs = np.asarray(QUANTILES)


def pbad(prefix):
    F = np.sort(res[[f"{prefix}_q{int(q*100)}" for q in QUANTILES]].to_numpy(),
                axis=1)
    return np.array([np.interp(thr[i], F[i], qs, left=0.05, right=0.95)
                     for i in range(len(F))])


bad_csv = pd.read_csv(OUT / "badyear_scores.csv")
fig, ax = plt.subplots(figsize=(3.3, 2.7))
curves = [
    ("SES (local)", "ses", bad_csv["pbad_ses"].to_numpy(), 1.4, 1.0),
    ("GBM (global)", "gbm", bad_csv["pbad_gbm"].to_numpy(), 1.4, 1.0),
    ("Chronos-Bolt base", "chronos_bolt", pbad("chronos_base"), 2.0, 1.0),
]
for name, key, p, lw, alpha in curves:
    fpr, tpr, _ = roc_curve(badv, p)
    auc = roc_auc_score(badv, p)
    ax.plot(fpr, tpr, color=C[key], lw=lw, alpha=alpha,
            label=f"{name}  ({auc:.3f})")
# fixed-alert-budget operating point on the TSFM curve (flag rate = base rate)
p_base = pbad("chronos_base")
tau = np.quantile(p_base, 1 - badv.mean())
flagged = p_base >= tau
tp = (flagged & (badv == 1)).sum()
op_tpr = tp / badv.sum()
op_fpr = (flagged & (badv == 0)).sum() / (badv == 0).sum()
ax.plot([op_fpr], [op_tpr], "o", ms=6, color=C["chronos_bolt"],
        markeredgecolor="white", markeredgewidth=0.8, zorder=5)
ax.annotate("fixed alert budget\n(21.8% flagged)", (op_fpr, op_tpr),
            xytext=(14, -6), textcoords="offset points", fontsize=6.5,
            color="#333333",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#999999"))
ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.7, ls="--", zorder=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.legend(frameon=False, fontsize=6.8, loc="lower right", title="AUC",
          title_fontsize=7, handlelength=1.6, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(FIG / "fig_badyear.pdf", bbox_inches="tight")
plt.close(fig)

print("wrote", sorted(p.name for p in FIG.glob("fig_*.pdf")))
