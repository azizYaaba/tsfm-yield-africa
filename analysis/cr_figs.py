"""Figures: main comparison with TabPFN, ROC with every probabilistic method (main text) and
1:1 observed-vs-forecast plots per crop (appendix). Run from the repository root."""
import sys, warnings; sys.path.insert(0, '.'); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from run_bench import load_series, test_points, QUANTILES
FIG = "figures/"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.grid": True, "grid.color": "#E4E4E4", "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42})
d = pd.read_parquet('out/predictions_all.parquet')
_t = pd.read_parquet('out/predictions_tabpfn.parquet')
for _c in _t.columns:
    if _c.startswith(('tabpfn', 'crps_tabpfn')): d[_c] = _t[_c].values
series, _ = load_series(); pts = test_points(series); qs = np.asarray(QUANTILES)
thr = np.array([np.percentile(series[k][1][series[k][0] < Y], 20) for k, Y, _ in pts])
bad = (d.y_true.to_numpy() < thr).astype(int)
def pbad(m):
    F = np.sort(d[[f"{m}_q{int(q*100)}" for q in qs]].to_numpy(), axis=1)
    return np.array([np.interp(thr[i], F[i], qs, left=.05, right=.95) for i in range(len(F))])
# (label, column, color, lw, ls) -- same entity colours as the other figures
CUR = [("Chronos-Bolt base", "chronos_base", "#009E73", 2.0, "-"),
       ("Chronos-2", "chronos2", "#CC79A7", 1.0, "-"),
       ("Chronos-Bolt small", "chronos", "#009E73", 1.0, "--"),
       ("TimesFM-2.5", "timesfm25", "#56B4E9", 1.0, "-"),
       ("Bolt small, fine-tuned", "bolt_ft", "#009E73", 1.0, ":"),
       ("TabPFN-2 (lag features)", "tabpfn", "#7A5195", 1.3, "-"),
       ("SES (local)", "ses", "#0072B2", 1.3, "-"),
       ("GBM (global)", "gbm", "#E69F00", 1.3, "-"),
       ("Naive", "naive", "#888888", 1.0, "-"),
       ("Moirai-2", "moirai2_small", "#D55E00", 1.0, "-"),
       ("DeepAR (global)", "deepar", "#444444", 1.0, ":")]
fig, ax = plt.subplots(figsize=(3.3, 3.0))
for name, m, c, lw, ls in CUR:
    p = pbad(m); fpr, tpr, _ = roc_curve(bad, p)
    ax.plot(fpr, tpr, color=c, lw=lw, ls=ls, label=f"{name}  ({roc_auc_score(bad, p):.3f})", zorder=4 if m == "chronos_base" else 2)
p = pbad("chronos_base"); fl = p >= np.quantile(p, 1 - bad.mean())
ax.plot([(fl & (bad == 0)).sum() / (bad == 0).sum()], [(fl & (bad == 1)).sum() / bad.sum()], "o", ms=5.5,
        color="#009E73", markeredgecolor="white", markeredgewidth=0.8, zorder=5)
ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.7, ls="--", zorder=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.legend(frameon=False, fontsize=5.8, loc="lower right", title="AUC", title_fontsize=6.5,
          handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
fig.tight_layout(); fig.savefig(FIG + "fig_badyear.pdf", bbox_inches="tight"); plt.close(fig)

# 1:1 plots
MODELS = [("Chronos-Bolt base (zero-shot)", "chronos_base"), ("Bolt small, fine-tuned", "bolt_ft"), ("GBM tuned (global)", "gbm_tuned")]
CROPS = ["Maize", "Sorghum", "Millet"]
fig, axes = plt.subplots(len(MODELS), 3, figsize=(7.0, 6.6))
for i, (lab, m) in enumerate(MODELS):
    for j, c in enumerate(CROPS):
        g = d[d['product'] == c]; ax = axes[i, j]; e = g[m] - g.y_true
        hi = float(np.quantile(np.r_[g.y_true, g[m]], 0.995)) * 1.05
        ax.scatter(g.y_true, g[m], s=4, alpha=0.25, color="#009E73" if m != "gbm_tuned" else "#E69F00", linewidths=0, rasterized=True)
        ax.plot([0, hi], [0, hi], color="#444444", lw=0.7, ls="--")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        r = np.corrcoef(g.y_true, g[m])[0, 1]
        ax.text(0.04, 0.96, f"n = {len(g):,}\nMAE {e.abs().mean():.3f}\nRMSE {np.sqrt((e**2).mean()):.3f}\nbias {e.mean():+.3f}\n$r$ = {r:.2f}",
                transform=ax.transAxes, va="top", fontsize=6.8)
        if i == 0: ax.set_title(c, fontsize=9)
        if i == len(MODELS) - 1: ax.set_xlabel("Observed yield (t/ha)")
        if j == 0: ax.set_ylabel(f"{lab}\nforecast (t/ha)", fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG + "fig_one_to_one.pdf", bbox_inches="tight", dpi=300); plt.close(fig)
print("ok")

# ---------------------------------------------------------------- main figure with TabPFN
import json
t = pd.read_parquet('out/predictions_tabpfn.parquet')
assert (t.fnid.values == d.fnid.values).all() and (t.year.values == d.year.values).all()
for c in t.columns:
    if c.startswith(('tabpfn', 'crps_tabpfn')): d[c] = t[c].values
C = {"clim": "#444444", "naive": "#888888", "ses": "#0072B2", "gbm": "#E69F00", "tabpfn": "#7A5195", "chronos": "#009E73",
     "chronos_base": "#009E73", "bolt_ft": "#009E73", "chronos2": "#CC79A7", "moirai2_small": "#D55E00", "timesfm25": "#56B4E9"}
LBL = {"naive": "Naive", "ses": "SES (local)", "gbm": "GBM (global)", "tabpfn": "TabPFN-2 (lag features)", "chronos": "Chronos-Bolt small",
       "chronos_base": "Chronos-Bolt base", "chronos2": "Chronos-2", "moirai2_small": "Moirai-2", "timesfm25": "TimesFM-2.5",
       "bolt_ft": "Bolt small, fine-tuned"}
groups = [["naive", "ses", "gbm"], ["tabpfn"], ["chronos", "chronos_base", "chronos2", "moirai2_small", "timesfm25"], ["bolt_ft"]]
order = [m for g in groups for m in g]; seps = np.cumsum([len(g) for g in groups])[:-1] - 0.5
sid = (d.fnid + '|' + d['product'] + '|' + d.season_name).to_numpy(); codes = pd.factorize(sid)[0]; nS = codes.max() + 1
def ci_ratio(num, den, n=2000):
    a = np.bincount(codes, num, nS); b = np.bincount(codes, den, nS); rng = np.random.default_rng(0)
    ix = rng.integers(0, nS, size=(n, nS)); r = a[ix].sum(1) / b[ix].sum(1)
    return float(num.sum() / den.sum()), float(np.quantile(r, .025)), float(np.quantile(r, .975))
ca = (d.clim - d.y_true).abs().to_numpy(); ci = {}
for m in order + ["theta"]:
    ci[m] = {"relMAE": ci_ratio((d[m] - d.y_true).abs().to_numpy(), ca)}
    if "crps_" + m in d: ci[m]["relCRPS"] = ci_ratio(d["crps_" + m].to_numpy(), d.crps_clim.to_numpy())
old = json.load(open('out/fig_main_ci.json'))
print("CI check vs fig_main_ci.json:", {m: (round(ci[m]["relMAE"][1], 4), old[m]["relMAE_lo"], round(ci[m]["relMAE"][2], 4), old[m]["relMAE_hi"]) for m in ["gbm", "chronos_base"]})
json.dump(ci, open('out/camera_ready_fig_main_ci.json', 'w'), indent=1)
ypos = -np.arange(len(order), dtype=float); bold = {"chronos", "chronos_base", "chronos2", "moirai2_small", "timesfm25", "bolt_ft"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
for ax, key, title, xlo, xhi, ref, lab in [(axes[0], "relMAE", "Point accuracy (relMAE)", 0.60, 0.77, ci["theta"]["relMAE"][0], "Theta\n(best time-series baseline)"),
                                           (axes[1], "relCRPS", "Probabilistic accuracy (relCRPS)", 0.61, 0.83, ci["gbm"]["relCRPS"][0], "GBM\n(quantile)")]:
    for yy, m in zip(ypos, order):
        v, lo, hi = ci[m][key]
        ax.plot([xlo, v], [yy, yy], color="#DDDDDD", lw=0.6, zorder=1)
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=C[m], elinewidth=0.9, capsize=1.8, capthick=0.9, alpha=0.7, zorder=2)
        ax.plot([v], [yy], "D" if m == "bolt_ft" else ("s" if m == "tabpfn" else "o"), ms=6.5 if m in bold else 5.5, color=C[m], markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(hi + 0.005, yy, f"{v:.3f}", ha="left", va="center", fontsize=6.8, color="#333333")
    for s_ in seps: ax.axhline(-s_, color="#BBBBBB", lw=0.6, ls=(0, (1, 2)))
    ax.axvline(ref, color="#444444", lw=0.8, ls="--", zorder=2)
    ax.text(ref, 0.62, lab, fontsize=6.5, color="#444444", ha="center", va="bottom", linespacing=1.1)
    ax.set_title(title, pad=14); ax.set_xlim(xlo, xhi); ax.set_ylim(ypos[-1] - 0.7, 0.85); ax.grid(visible=False); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ypos); axes[0].set_yticklabels([LBL[m] for m in order])
for lab_, m in zip(axes[0].get_yticklabels(), order):
    if m in bold: lab_.set_fontweight("bold")
fig.tight_layout(); fig.savefig(FIG + "fig_main.pdf", bbox_inches="tight"); plt.close(fig)
print("fig_main ok")
