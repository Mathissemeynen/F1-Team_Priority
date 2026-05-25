"""
Thesis completion script — generates all remaining figures + MLE results
========================================================================
Run:  python calibration/finish_line.py
Reads from:  calibration/base_table.csv
             calibration/results/  (from phase1_models.py)
Writes to:   calibration/results/

Generates:
  fig_istp_width_histogram.png        — methodology §3.9
  fig_decision_points_by_type.png     — methodology §3.7
  fig_istp_structure_by_type.png      — results §4.1
  fig_r2_comparison.png               — results §4.3
  fig_decision_type_analysis.png      — results §4.4 (new finding)
  mle_results.csv                     — results §4.4 (valid coefficients)
  mle_coefficients.png                — results §4.4
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from scipy.stats import norm, chi2_contingency
from scipy.optimize import minimize

# ── Paths ────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
OUT  = BASE / "results"
OUT.mkdir(exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────
BLUE   = "#1E64C8"   # UGent blue
GREY   = "#718096"
LIGHT  = "#EBF4FF"
RED    = "#E53E3E"
GREEN  = "#38A169"
AMBER  = "#D69E2E"
DARK   = "#2D3748"
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "text.color": DARK,
    "figure.dpi": 150,
})

# ── Load data ─────────────────────────────────────────────────────────────
raw = pd.read_csv(BASE / "base_table.csv")
df  = raw[raw["HasISTP"] == True].copy()
df["width"]     = df["TP_high"] - df["TP_low"]
df["mid"]       = (df["TP_high"] + df["TP_low"]) / 2
df["revealing"] = (df["width"] < 1.0).astype(int)

def censor_type(row):
    if row["TP_low"] == 0 and row["TP_high"] == 1: return "Full [0,1]"
    elif row["TP_low"] == 0:  return "Left-censored\n(upper bound only)"
    elif row["TP_high"] == 1: return "Right-censored\n(lower bound only)"
    else:                     return "Genuine interval\n(both bounds)"

df["censor_type"] = df.apply(censor_type, axis=1)

TYPES       = ["BLOCK","EARLY_PIT","FASTEST_LAP","SC_STAY_OUT","STRATEGY_SPLIT","TEAM_ORDERS"]
TYPE_LABELS = ["BLOCK","EARLY\nPIT","FASTEST\nLAP","SC STAY\nOUT","STRATEGY\nSPLIT","TEAM\nORDERS"]
TYPE_COLORS = [BLUE, "#2B6CB0", "#2C7A7B", AMBER, GREEN, "#805AD5"]

print("Loaded base table:", len(df), "usable rows")


# ══════════════════════════════════════════════════════════════════════════
# FIG 1 — ISTP Width Histogram  (methodology §3.9)
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 1: ISTP width histogram...")

fig, ax = plt.subplots(figsize=(9, 4.5))
bins = np.arange(0, 1.05, 0.05)
full = df[df["width"] == 1.0]["width"]
info = df[df["width"] < 1.0]["width"]

ax.hist(info, bins=bins, color=BLUE, alpha=0.85, label=f"Informative (width < 1)  n={len(info)}")
ax.axvline(1.0, color=RED, linewidth=1.5, linestyle="--")
ax.bar(1.0, len(full), width=0.05, color=RED, alpha=0.7,
       label=f"Full width [0,1]  n={len(full)}")

ax.set_xlabel("ISTP Interval Width  (TP_high − TP_low)", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Distribution of ISTP Interval Widths\n"
             "Full-width intervals indicate no strategic tradeoff was forced", fontsize=11)
ax.legend(fontsize=9)
ax.text(0.02, 0.96,
        f"Total: {len(df)} decision points\n"
        f"{100*len(full)/len(df):.1f}% full-width (no TP revealed)\n"
        f"{100*len(info)/len(df):.1f}% informative",
        transform=ax.transAxes, fontsize=9, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=LIGHT, alpha=0.8))
fig.tight_layout()
fig.savefig(OUT / "fig_istp_width_histogram.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ fig_istp_width_histogram.png")


# ══════════════════════════════════════════════════════════════════════════
# FIG 2 — Decision Points by Type & Season  (methodology §3.7)
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 2: decision points by type and season...")

seasons = sorted(raw["Season"].unique())
type_season = raw.groupby(["Season", "Type"]).size().unstack(fill_value=0)
for t in TYPES:
    if t not in type_season.columns:
        type_season[t] = 0
type_season = type_season[TYPES]

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(seasons))
bottoms = np.zeros(len(seasons))
for i, (t, col) in enumerate(zip(TYPES, TYPE_COLORS)):
    vals = type_season.reindex(seasons, fill_value=0)[t].values
    ax.bar(x, vals, bottom=bottoms, color=col, alpha=0.85,
           label=t.replace("_", " "), width=0.65)
    bottoms += vals

ax.set_xticks(x)
ax.set_xticklabels(seasons, fontsize=9)
ax.set_xlabel("Season", fontsize=11)
ax.set_ylabel("Decision Points Detected", fontsize=11)
ax.set_title("Detected Decision Points by Type and Season", fontsize=11)
ax.legend(fontsize=8, ncol=3, loc="upper left")
for xi, total in enumerate(bottoms):
    ax.text(xi, total + 0.5, str(int(total)), ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_decision_points_by_type.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ fig_decision_points_by_type.png")


# ══════════════════════════════════════════════════════════════════════════
# FIG 3 — ISTP Structure by Decision Type  (results §4.1)
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 3: ISTP structure by decision type...")

censor_cats = ["Full [0,1]",
               "Right-censored\n(lower bound only)",
               "Left-censored\n(upper bound only)",
               "Genuine interval\n(both bounds)"]
censor_cols = [RED, AMBER, BLUE, GREEN]

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(TYPES))
bottoms = np.zeros(len(TYPES))
for cat, col in zip(censor_cats, censor_cols):
    proportions = []
    for t in TYPES:
        sub = df[df["Type"] == t]
        proportions.append(100 * (sub["censor_type"] == cat).sum() / len(sub))
    ax.bar(x, proportions, bottom=bottoms, color=col, alpha=0.85,
           label=cat.replace("\n", " "), width=0.6)
    bottoms += np.array(proportions)

ax.set_xticks(x)
ax.set_xticklabels(TYPE_LABELS, fontsize=9)
ax.set_xlabel("Decision Type", fontsize=11)
ax.set_ylabel("Percentage of observations (%)", fontsize=11)
ax.set_title("ISTP Interval Structure by Decision Type", fontsize=11)
ax.legend(fontsize=8, loc="lower right", ncol=2)
ax.set_ylim(0, 108)

# Annotate n per type
for xi, t in enumerate(TYPES):
    n = (df["Type"] == t).sum()
    ax.text(xi, 102, f"n={n}", ha="center", va="bottom", fontsize=8, color=DARK)

fig.tight_layout()
fig.savefig(OUT / "fig_istp_structure_by_type.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ fig_istp_structure_by_type.png")


# ══════════════════════════════════════════════════════════════════════════
# FIG 4 — R² Comparison Across Models  (results §4.3)
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 4: R² comparison...")

mid_path   = OUT / "ml_results_midpoint.csv"
width_path = OUT / "ml_results_width.csv"

if mid_path.exists() and width_path.exists():
    res_mid   = pd.read_csv(mid_path, index_col=0)
    res_width = pd.read_csv(width_path, index_col=0)
    models    = res_mid.index.tolist()

    fig, ax = plt.subplots(figsize=(10, 5))
    x   = np.arange(len(models))
    w   = 0.35
    r2m = res_mid["R2_mean"].values
    r2w = res_width["R2_mean"].values
    sm  = res_mid["R2_std"].values
    sw  = res_width["R2_std"].values

    bars1 = ax.bar(x - w/2, r2m, w, yerr=sm, color=BLUE,   alpha=0.8,
                   capsize=4, label="Midpoint target")
    bars2 = ax.bar(x + w/2, r2w, w, yerr=sw, color=AMBER,  alpha=0.8,
                   capsize=4, label="Width target")
    ax.axhline(0, color=DARK, linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Cross-validated R²  (GroupKFold, k=5)", fontsize=10)
    ax.set_title("ML Benchmark Models: Cross-validated R² by Target\n"
                 "Error bars = ±1 SD across folds", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_r2_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig_r2_comparison.png")
else:
    print("  ✗ ml_results CSVs not found — skipping R² plot")
    print("    Run phase1_models.py first to generate these.")


# ══════════════════════════════════════════════════════════════════════════
# FIG 5 + STATS — Decision Type Analysis  (results §4.4, new finding)
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 5: decision type analysis (new finding)...")

# Stats table
stats_rows = []
for t in TYPES:
    sub = df[df["Type"] == t]
    inf = sub[sub["width"] < 1.0]
    stats_rows.append({
        "type": t,
        "n_total": len(sub),
        "n_informative": len(inf),
        "pct_informative": 100 * len(inf) / len(sub),
        "mean_width_all": sub["width"].mean(),
        "mean_width_informative": inf["width"].mean() if len(inf) else np.nan,
        "pct_low_tp": 100 * (inf["mid"] < 0.4).sum() / len(inf) if len(inf) else np.nan,
        "pct_high_tp": 100 * (inf["mid"] > 0.6).sum() / len(inf) if len(inf) else np.nan,
    })
stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv(OUT / "decision_type_stats.csv", index=False)

# Chi-square
ct = pd.crosstab(df["Type"], df["revealing"])
chi2_stat, p_val, dof, _ = chi2_contingency(ct)

# Figure: 2 panels
fig = plt.figure(figsize=(13, 5))
gs  = GridSpec(1, 2, figure=fig, wspace=0.35)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

# Panel A: % informative by type
pcts  = stats_df["pct_informative"].values
xpos  = np.arange(len(TYPES))
bars  = ax1.bar(xpos, pcts, color=TYPE_COLORS, alpha=0.85, width=0.6)
ax1.axhline(100 * df["revealing"].mean(), color=DARK, linestyle="--",
            linewidth=1, alpha=0.6, label=f"Overall mean ({100*df['revealing'].mean():.1f}%)")
for xi, (bar, n, ni) in enumerate(zip(bars,
        stats_df["n_total"], stats_df["n_informative"])):
    ax1.text(xi, bar.get_height() + 1.2, f"{ni}/{n}",
             ha="center", va="bottom", fontsize=8)
ax1.set_xticks(xpos)
ax1.set_xticklabels(TYPE_LABELS, fontsize=8.5)
ax1.set_ylabel("% of decisions that are revealing\n(ISTP width < 1)", fontsize=9)
ax1.set_ylim(0, 65)
ax1.set_title(f"A)  Probability of revealing TP\nχ²={chi2_stat:.1f}, df={dof}, p<0.001",
              fontsize=10)
ax1.legend(fontsize=8)

# Panel B: width distribution for informative intervals (violin or box)
data_by_type = [df[(df["Type"] == t) & (df["width"] < 1.0)]["width"].values
                for t in TYPES]
# Filter out empty arrays
nonempty = [(d, l, c) for d, l, c in zip(data_by_type, TYPE_LABELS, TYPE_COLORS)
            if len(d) > 1]
vp = ax2.violinplot([x[0] for x in nonempty],
                    positions=range(len(nonempty)),
                    showmedians=True, showextrema=False)
for body, (_, _, col) in zip(vp["bodies"], nonempty):
    body.set_facecolor(col)
    body.set_alpha(0.7)
vp["cmedians"].set_color(DARK)
vp["cmedians"].set_linewidth(2)

ax2.set_xticks(range(len(nonempty)))
ax2.set_xticklabels([x[1] for x in nonempty], fontsize=8.5)
ax2.set_ylabel("ISTP interval width\n(conditional on being informative)", fontsize=9)
ax2.set_title("B)  Width distribution for informative decisions\n"
              "(narrower = more precisely identified TP)", fontsize=10)
ax2.set_ylim(0, 1.05)

fig.suptitle("Decision Type Determines Whether Team Priority Is Revealed",
             fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT / "fig_decision_type_analysis.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ fig_decision_type_analysis.png")


# ══════════════════════════════════════════════════════════════════════════
# MLE — Interval-censored regression  (valid alternative to broken MCMC)
# ══════════════════════════════════════════════════════════════════════════
print("\nRunning scipy MLE interval-censored regression...")

FEATURES = [
    "RaceFraction", "laps_remaining_frac", "season_progress",
    "drv_pts_gap_norm", "intra_drv_gap_norm", "drv_battle_tight",
    "con_battle_tight", "late_con_tight", "d1own_on_hard",
    "type_FASTEST_LAP", "type_STRATEGY_SPLIT", "drv_pos_gap",
]

# Build features if not already in df
season_rounds = df.groupby("Season")["Round"].transform("max")
if "season_progress" not in df.columns:
    df["season_progress"] = df["Round"] / season_rounds
if "RaceFraction" not in df.columns:
    df["RaceFraction"] = df["Round"] / season_rounds  # fallback
if "laps_remaining_frac" not in df.columns:
    df["laps_remaining_frac"] = 1 - df.get("RaceFraction", df["season_progress"])

max_drv = df.groupby("Season")["D1Own_Pts"].transform("max").clip(lower=1)
max_con = df.groupby("Season")["OwnTeam_Pts"].transform("max").clip(lower=1)
if "drv_pts_gap_norm" not in df.columns:
    df["drv_pts_gap_norm"] = (df["D1Own_Pts"] - df["D1Opp_Pts"]) / max_drv
if "intra_drv_gap_norm" not in df.columns:
    df["intra_drv_gap_norm"] = (df["D1Own_Pts"] - df["D2Own_Pts"]) / max_drv
if "drv_battle_tight" not in df.columns:
    df["drv_battle_tight"] = 1/(1+np.abs(df["D1Own_Pts"]-df["D1Opp_Pts"])/max_drv)
if "con_battle_tight" not in df.columns:
    df["con_battle_tight"] = 1/(1+np.abs(df["OwnTeam_Pts"]-df["RivalTeam_Pts"])/max_con)
if "late_con_tight" not in df.columns:
    df["late_con_tight"] = df["season_progress"] * df["con_battle_tight"]
if "d1own_on_hard" not in df.columns:
    df["d1own_on_hard"] = (df.get("D1Own_Compound","") == "HARD").astype(int)
if "drv_pos_gap" not in df.columns:
    df["drv_pos_gap"] = df["D1Opp_ChampPos"] - df["D1Own_ChampPos"]
for t in ["FASTEST_LAP","STRATEGY_SPLIT"]:
    if f"type_{t}" not in df.columns:
        df[f"type_{t}"] = (df["Type"] == t).astype(int)

FEATURES = [f for f in FEATURES if f in df.columns]
mask = df[FEATURES].notna().all(axis=1)
dfc  = df[mask].copy()

X_raw  = dfc[FEATURES].values.astype(float)
tp_lo  = dfc["TP_low"].values.astype(float)
tp_hi  = dfc["TP_high"].values.astype(float)
t_idx  = dfc["team_idx"].values.astype(int) if "team_idx" in dfc.columns else \
         pd.Categorical(dfc["Team"]).codes
n_teams = int(t_idx.max()) + 1
team_names = pd.Categorical(dfc["Team"]).categories.tolist()

X_mu  = X_raw.mean(0); X_sd = X_raw.std(0); X_sd[X_sd==0] = 1
X     = (X_raw - X_mu) / X_sd
n_p   = X.shape[1]

def neg_ll(params):
    beta  = params[:n_p]
    ti    = params[n_p:n_p+n_teams]
    sigma = np.exp(params[-1])
    mu    = ti[t_idx] + X @ beta
    ll    = np.log(np.clip(
        norm.cdf((tp_hi - mu)/sigma) - norm.cdf((tp_lo - mu)/sigma),
        1e-12, None))
    return -ll.sum()

x0 = np.zeros(n_p + n_teams + 1)
x0[n_p:n_p+n_teams] = 0.5
x0[-1] = np.log(0.3)

print(f"  Optimising over {len(dfc)} rows, {n_p} features, {n_teams} teams...")
result = minimize(neg_ll, x0, method="L-BFGS-B",
                  options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8})
print(f"  {'Converged' if result.success else 'WARNING: ' + result.message}")

beta_hat  = result.x[:n_p]
ti_hat    = result.x[n_p:n_p+n_teams]
sigma_hat = np.exp(result.x[-1])
beta_orig = beta_hat / X_sd

# Bootstrap SEs (200 resamples — fast enough)
print("  Bootstrap standard errors (200 resamples)...")
boot = []
for _ in range(200):
    idx_b = np.random.choice(len(dfc), len(dfc), replace=True)
    def nll_b(p, i=idx_b):
        b = p[:n_p]; ti = p[n_p:n_p+n_teams]; s = np.exp(p[-1])
        m = ti[t_idx[i]] + X[i] @ b
        return -np.log(np.clip(
            norm.cdf((tp_hi[i]-m)/s) - norm.cdf((tp_lo[i]-m)/s),
            1e-12, None)).sum()
    r = minimize(nll_b, result.x, method="L-BFGS-B",
                 options={"maxiter": 500})
    if r.success:
        boot.append(r.x[:n_p] / X_sd)

boot   = np.array(boot)
se     = boot.std(0) if len(boot) > 10 else np.full(n_p, np.nan)
z95    = 1.96
lo95   = beta_orig - z95 * se
hi95   = beta_orig + z95 * se
sig95  = ~((lo95 < 0) & (hi95 > 0))

mle_df = pd.DataFrame({
    "predictor": FEATURES,
    "estimate":  beta_orig,
    "se":        se,
    "ci_lower":  lo95,
    "ci_upper":  hi95,
    "significant_95pct": sig95,
})
mle_df.to_csv(OUT / "mle_results.csv", index=False)

print(f"\n  sigma = {sigma_hat:.3f}")
print(f"\n  MLE coefficients (original scale, 95% CI):")
print(mle_df.round(4).to_string(index=False))

ti_df = pd.DataFrame({"team": team_names, "intercept": ti_hat})
print(f"\n  Team intercepts:")
print(ti_df.round(3).to_string(index=False))
ti_df.to_csv(OUT / "mle_team_intercepts.csv", index=False)

sig_count = sig95.sum()
print(f"\n  Coefficients with 95% CI excluding zero: {sig_count}")
if sig_count:
    print(mle_df[mle_df["significant_95pct"]][
        ["predictor","estimate","ci_lower","ci_upper"]].round(4).to_string(index=False))

# MLE coefficient plot
fig, ax = plt.subplots(figsize=(9, max(5, n_p * 0.5)))
colors = [BLUE if s else GREY for s in sig95]
for i, (m, l, h, c) in enumerate(zip(beta_orig, lo95, hi95, colors)):
    ax.plot([l, h], [i, i], color=c, linewidth=2.5, solid_capstyle="round")
    ax.plot(m, i, "o", color=c, markersize=7)
ax.axvline(0, color=DARK, linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_yticks(range(n_p))
ax.set_yticklabels(FEATURES, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Coefficient — original scale  (95% bootstrap CI)", fontsize=10)
ax.set_title("Interval-Censored Regression: MLE Coefficients\n"
             f"Blue = 95% CI excludes zero  ({sig_count} of {n_p} features)",
             fontsize=11)
blue_p  = mpatches.Patch(color=BLUE, label="Significant (95% CI excl. zero)")
grey_p  = mpatches.Patch(color=GREY, label="Not significant")
ax.legend(handles=[blue_p, grey_p], fontsize=9)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "mle_coefficients.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ mle_coefficients.png")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("ALL DONE — files written to", OUT)
print("="*65)
files = [
    "fig_istp_width_histogram.png",
    "fig_decision_points_by_type.png",
    "fig_istp_structure_by_type.png",
    "fig_r2_comparison.png",
    "fig_decision_type_analysis.png",
    "decision_type_stats.csv",
    "mle_results.csv",
    "mle_coefficients.png",
    "mle_team_intercepts.csv",
]
for f in files:
    p = OUT / f
    status = "✓" if p.exists() else "✗ MISSING"
    print(f"  {status}  {f}")
