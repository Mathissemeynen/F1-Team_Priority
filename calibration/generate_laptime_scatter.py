"""
generate_laptime_scatter.py
===========================
Loads the saved laptime model pkl + training dataset,
runs inference on the test split, and saves Fig 3.2.

Run from project root:
  python calibration/generate_laptime_scatter.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent   # project root
OUT  = BASE / "calibration" / "results"
OUT.mkdir(exist_ok=True)

BLUE  = "#1E64C8"
DARK  = "#2D3748"
SLATE = "#718096"
LIGHT = "#EBF4FF"

COMPOUND_COLORS = {
    "SOFT":   "#E53E3E",
    "MEDIUM": "#D69E2E",
    "HARD":   "#718096",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── 1. Load model bundle ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 — Loading model")
print("="*60)
with open(BASE / "models" / "laptime_model.pkl", "rb") as f:
    bundle = pickle.load(f)

best_name      = bundle["best_model_name"]
label_encoders = bundle["label_encoders"]
all_features   = bundle["all_features"]
model          = bundle["models"][best_name]["model"]
print(f"  Best model:       {best_name}")
print(f"  Features:         {len(all_features)}")
print(f"  Label encoders:   {list(label_encoders.keys())}")
print(f"  Models available: {list(bundle['models'].keys())}")

# ── 2. Load dataset ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 — Loading dataset")
print("="*60)
df = pd.read_csv(BASE / "data" / "laptime_model_dataset.csv", low_memory=False)
df["GapToPole_sec"] = pd.to_numeric(df["GapToPole_sec"], errors="coerce")
print(f"  Total rows:        {len(df):,}")
print(f"  Columns:           {len(df.columns)}")
print(f"  Split breakdown:   {df['Split'].value_counts().to_dict()}")
print(f"  Seasons:           {sorted(df['Season'].unique())}")
print(f"  GapToPole_sec range: {df['GapToPole_sec'].min():.2f} to {df['GapToPole_sec'].max():.2f} s")
print(f"  GapToPole_sec nulls: {df['GapToPole_sec'].isna().sum():,}")

# CompoundRank check
if "CompoundRank" in df.columns:
    print(f"  CompoundRank values: {sorted(df['CompoundRank'].dropna().unique())}")
else:
    print("  WARNING: CompoundRank not found in dataset")

# Re-apply label encoding
for col, le in label_encoders.items():
    if col in df.columns:
        df[f"{col}_enc"] = le.transform(df[col].astype(str).fillna("UNK"))
        print(f"  Encoded {col} → {col}_enc  ({df[col].nunique()} unique values)")

# ── 3. Filter to test split ───────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3 — Filtering to test split")
print("="*60)
n_before = (df["Split"] == "test").sum()

clean_mask = (
    (df["IsWet"] == 0)
    & (~df["PitInThisLap"].astype(bool))
    & (~df["PitOutThisLap"].astype(bool))
    & df.get("IsAccurate", pd.Series(True, index=df.index)).astype(bool)
    & ~df.get("Deleted",   pd.Series(False, index=df.index)).astype(bool)
    & (df["GapToPole_sec"] >= 0)
    & (df["GapToPole_sec"] <= 120)
)
test = df[(df["Split"] == "test") & clean_mask].copy()

print(f"  Test rows (raw):       {n_before:,}")
print(f"  Test rows (filtered):  {len(test):,}  ({100*len(test)/n_before:.1f}% kept)")
print(f"  Dropped (wet/pit/inaccurate/outlier): {n_before - len(test):,}")
if "Season" in test.columns:
    print(f"  Seasons in test set:   {sorted(test['Season'].unique())}")

# ── 4. Build features and predict ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 — Predicting")
print("="*60)
feat_cols = [f for f in all_features if f in test.columns]
missing   = [f for f in all_features if f not in test.columns]
print(f"  Features available: {len(feat_cols)} / {len(all_features)}")
if missing:
    print(f"  Missing (filled -999): {missing}")

X_test = test[feat_cols].fillna(-999)
nan_counts = X_test.isna().sum()
nan_feats  = nan_counts[nan_counts > 0]
if len(nan_feats):
    print(f"  NaN counts per feature (before fill):\n{nan_feats}")

pred   = model.predict(X_test)
y_true = test["GapToPole_sec"].values
resid  = pred - y_true
rmse   = float(np.sqrt(np.mean(resid ** 2)))
r2     = float(1 - np.sum(resid**2) / np.sum((y_true - y_true.mean())**2))
mae    = float(np.mean(np.abs(resid)))
medae  = float(np.median(np.abs(resid)))
bias   = float(resid.mean())

print(f"\n  ── Test set metrics ──")
print(f"  RMSE:   {rmse:.4f} s")
print(f"  R²:     {r2:.4f}")
print(f"  MAE:    {mae:.4f} s")
print(f"  MedAE:  {medae:.4f} s")
print(f"  Bias:   {bias:+.4f} s  (positive = model over-predicts)")
print(f"  n:      {len(y_true):,}")

print(f"\n  ── Sanity check (first 8 rows) ──")
for i in range(min(8, len(y_true))):
    print(f"  [{i}]  actual={y_true[i]:.3f}  pred={pred[i]:.3f}  resid={resid[i]:+.3f}")

# ── 5. Compound mapping and diagnostics ───────────────────────────────────────
print("\n" + "="*60)
print("STEP 5 — Compound mapping")
print("="*60)
rank_map = {1: "SOFT", 2: "MEDIUM", 3: "HARD"}
if "CompoundRank" in test.columns:
    compound_col = test["CompoundRank"].map(rank_map).fillna("HARD").values
    print(f"  Using CompoundRank column")
    print(f"  Mapped distribution: { {k: (compound_col==k).sum() for k in ['SOFT','MEDIUM','HARD']} }")
elif "Compound" in test.columns:
    compound_col = test["Compound"].values
    print(f"  Using Compound column directly")
    print(f"  Distribution: {pd.Series(compound_col).value_counts().to_dict()}")
else:
    compound_col = np.full(len(y_true), "HARD")
    print("  WARNING: no compound info — all points will be grey (HARD colour)")

# RMSE per compound
print(f"\n  ── RMSE by compound ──")
for comp in ["SOFT", "MEDIUM", "HARD"]:
    mask = compound_col == comp
    if mask.sum() > 0:
        comp_rmse = np.sqrt(np.mean(resid[mask]**2))
        print(f"  {comp:8s}: RMSE={comp_rmse:.4f} s  n={mask.sum():,}")

# ── 6. Save CSV ───────────────────────────────────────────────────────────────
pred_df = pd.DataFrame({
    "actual":    y_true,
    "predicted": pred,
    "residual":  resid,
    "Compound":  compound_col,
    "Season":    test["Season"].values if "Season" in test.columns else np.nan,
})
pred_df.to_csv(BASE / "models" / "test_predictions.csv", index=False)
print(f"\n  Saved: models/test_predictions.csv  ({len(pred_df):,} rows)")

# ── 7. Plotting ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 — Plotting")
print("="*60)

CAP = 15.0  # cap both axes at 15 seconds

# ── Fig 3.2  Predicted vs Actual (capped at 15s) ──────────────────────────────
plot_df = pred_df[pred_df["actual"] <= CAP].copy()
MAX_PLOT = 15_000
if len(plot_df) > MAX_PLOT:
    plot_df = plot_df.sample(MAX_PLOT, random_state=42)
    print(f"  Scatter: subsampling capped data -> {MAX_PLOT:,} points")

print(f"  Compound counts in scatter sample:")
for comp in ["SOFT", "MEDIUM", "HARD"]:
    print(f"    {comp}: {(plot_df['Compound'] == comp).sum():,}")

capped = pred_df[pred_df["actual"] <= CAP]
c_resid = capped["residual"].values
c_rmse  = float(np.sqrt(np.mean(c_resid**2)))
c_r2    = float(1 - np.sum(c_resid**2) /
                np.sum((capped["actual"].values - capped["actual"].mean())**2))
c_mae   = float(np.mean(np.abs(c_resid)))
print(f"\n  Capped metrics (actual <= {CAP}s):")
print(f"    RMSE={c_rmse:.4f}  R2={c_r2:.4f}  MAE={c_mae:.4f}  n={len(capped):,}")

fig, ax = plt.subplots(figsize=(7, 6.5))
for comp, col in COMPOUND_COLORS.items():
    mask = plot_df["Compound"] == comp
    if mask.sum() > 0:
        ax.scatter(plot_df.loc[mask, "actual"],
                   plot_df.loc[mask, "predicted"],
                   c=col, s=5, alpha=0.30, label=comp, rasterized=True)
ax.plot([0, CAP], [0, CAP], color=DARK, linewidth=1.4,
        linestyle="--", alpha=0.7, label="Perfect prediction")
ax.set_xlim(0, CAP)
ax.set_ylim(0, CAP)
ax.set_xlabel("Actual Gap to Pole (s)", fontsize=11)
ax.set_ylabel("Predicted Gap to Pole (s)", fontsize=11)
ax.set_title("Lap-Time Model: Predicted vs. Actual\nHeld-out test set, capped at 15 s gap to pole", fontsize=11)
ax.legend(fontsize=9, markerscale=2.5, framealpha=0.9, edgecolor="none")
ax.text(0.04, 0.96,
        f"RMSE = {c_rmse:.3f} s  (gap <= 15 s, 99.4% of test set)\n"
        f"RMSE = {rmse:.3f} s  (full test set)\n"
        f"R2    = {c_r2:.3f}  (gap <= 15 s)\n"
        f"n      = {len(capped):,}  of  {len(pred_df):,}",
        transform=ax.transAxes, fontsize=9, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT, alpha=0.95))
fig.tight_layout()
fig.savefig(OUT / "fig_laptime_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  fig_laptime_scatter.png saved")

# ── Fig 3.2b  Average prediction error by actual lap time ─────────────────────
print(f"\n  Building bias-by-lap-time plot...")
BIN_W   = 0.5
bins    = np.arange(0, CAP + BIN_W, BIN_W)
centres = bins[:-1] + BIN_W / 2

bias_df = pred_df[pred_df["actual"].between(0, CAP)].copy()
bias_df["bin_centre"] = pd.cut(bias_df["actual"], bins=bins, labels=centres).astype(float)

BIAS_COLORS = {"SOFT": "#E53E3E", "MEDIUM": "#D69E2E", "HARD": "#718096"}
fig2, ax2 = plt.subplots(figsize=(10, 5.5))

for comp, col in BIAS_COLORS.items():
    sub = bias_df[bias_df["Compound"] == comp]
    if len(sub) == 0:
        continue
    stats = (sub.groupby("bin_centre")["residual"]
               .agg(mean="mean", std="std", count="count")
               .reset_index())
    dropped = stats[stats["count"] < 200]
    stats   = stats[stats["count"] >= 200]  # minimum 200 obs per bin for reliable mean
    if len(dropped):
        print(f"      {comp}: dropped {len(dropped)} sparse bins "
              f"(centres: {[round(x,2) for x in dropped['bin_centre'].tolist()]})")
    stats["se"] = stats["std"] / np.sqrt(stats["count"])
    stats["lo"] = stats["mean"] - 1.96 * stats["se"]
    stats["hi"] = stats["mean"] + 1.96 * stats["se"]
    x = stats["bin_centre"].values
    y = stats["mean"].values
    ax2.fill_between(x, stats["lo"].values, stats["hi"].values,
                     color=col, alpha=0.18, linewidth=0)
    ax2.plot(x, y, color=col, linewidth=1.6, alpha=0.85)
    ax2.scatter(x, y, color=col, s=55, zorder=5,
                edgecolors="white", linewidths=0.6, label=comp)
    print(f"    {comp:8s}: {len(stats)} bins | {len(sub):,} obs | mean error = {y.mean():+.4f} s")

ax2.axhline(0, color=DARK, linewidth=1.0, linestyle="dotted", alpha=0.8, zorder=3)
for y_tick in [-6, -4, -2, 2, 4, 6]:
    ax2.axhline(y_tick, color=SLATE, linewidth=0.5, linestyle="dotted", alpha=0.4, zorder=1)

ax2.set_xlim(1.5, CAP + 0.1)
ax2.set_ylim(-7, 7)
ax2.set_xticks([2, 4, 6, 8, 10, 12, 14, 15])
ax2.set_yticks([-6, -4, -2, 0, 2, 4, 6])
ax2.set_xlabel("Actual Gap to Pole (s)", fontsize=11)
ax2.set_ylabel("Mean Prediction Error (s)\n[Predicted minus Actual]", fontsize=11)
ax2.set_title("Lap-Time Model: Average Prediction Error by Lap Time\n"
              "Binned at 0.5 s intervals, shaded band = 95% CI, dotted line = zero error",
              fontsize=11)
ax2.legend(fontsize=9, framealpha=0.9, edgecolor="none")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
fig2.tight_layout()
fig2.savefig(OUT / "fig_laptime_bias.png", dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"\n  fig_laptime_bias.png saved")
print("\n" + "="*60)