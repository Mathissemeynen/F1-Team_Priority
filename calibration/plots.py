"""
Remaining thesis figures
========================
Generates:
  Fig 3.1 — Pipeline flowchart          (no data needed)
  Fig 3.2 — Lap-time model scatter      (needs laptime model + master laps)
  Fig 3.3 — Overtake calibration curve  (needs overtake model + overtake dataset)

SET THE PATHS BELOW, then run:
  python calibration/generate_figures.py

All figures are saved to calibration/results/
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.gridspec import GridSpec
from pathlib import Path
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score

# ══════════════════════════════════════════════════════════════════════════
# PATHS — set these before running
# ══════════════════════════════════════════════════════════════════════════

BASE = Path(__file__).resolve().parent          # calibration/
OUT  = BASE / "results"
OUT.mkdir(exist_ok=True)

# Model files
LAPTIME_MODEL_PATH = BASE.parent / "models" / "laptime_model.pkl" 
OVERTAKE_MODEL_PATH = BASE.parent / "models" / "overtake_model.pkl"

# Data files — master laps (for lap-time scatter test set)
MASTER_LAPS_PATH = BASE.parent / "data" / "master_laps.csv"  

# Overtake dataset (the (lap, chaser, leader) rows with overtake outcome)
# If you saved this during training, point to it here.
# If not, set to None and the script will reconstruct it from master_laps.
OVERTAKE_DATA_PATH  = None   # e.g. BASE.parent / "data" / "overtake_dataset.csv"

# Column names — adjust if yours differ
LAPTIME_TARGET_COL  = "LapTime_sec"
OVERTAKE_TARGET_COL = "overtook_next_lap"   # binary: 1 = chaser was ahead next lap
COMPOUND_COL        = "Compound"
SEASON_COL          = "Season"

# ── Style ────────────────────────────────────────────────────────────────
BLUE   = "#1E64C8"
DARK   = "#2D3748"
SLATE  = "#718096"
LIGHT  = "#EBF4FF"
RED    = "#E53E3E"
GREEN  = "#38A169"
AMBER  = "#D69E2E"

COMPOUND_COLORS = {
    "SOFT":         "#E53E3E",
    "MEDIUM":       "#D69E2E",
    "HARD":         "#718096",
    "INTERMEDIATE": "#38A169",
    "WET":          "#3182CE",
}

plt.rcParams.update({
    "font.family":        "sans-serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.labelcolor":    DARK,
    "xtick.color":        DARK,
    "ytick.color":        DARK,
    "text.color":         DARK,
    "figure.dpi":         150,
})


# ══════════════════════════════════════════════════════════════════════════
# FIG 3.1 — Pipeline flowchart
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 3.1: pipeline flowchart...")

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis("off")

def box(ax, x, y, w, h, text, subtext="", fill=BLUE, alpha=0.15, textcol=DARK, fontsize=9):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.08",
                          facecolor=fill, alpha=alpha,
                          edgecolor=fill, linewidth=2)
    ax.add_patch(rect)
    if subtext:
        ax.text(x + w/2, y + h*0.62, text,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=fill, wrap=True)
        ax.text(x + w/2, y + h*0.28, subtext,
                ha="center", va="center", fontsize=fontsize - 1.5,
                color=SLATE, style="italic", wrap=True)
    else:
        ax.text(x + w/2, y + h/2, text,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=fill, wrap=True)

def arrow(ax, x1, y1, x2, y2, col=SLATE):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col,
                                lw=1.8, mutation_scale=14))

def group_label(ax, x, y, w, h, label, col):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.15",
                          facecolor=col, alpha=0.06,
                          edgecolor=col, linewidth=1.5, linestyle="--")
    ax.add_patch(rect)
    ax.text(x + 0.15, y + h - 0.18, label,
            ha="left", va="top", fontsize=8,
            color=col, fontweight="bold", alpha=0.8)

# Background group panels
group_label(ax, 0.2, 5.8, 5.0, 2.9, "① Data collection",   "#2B6CB0")
group_label(ax, 0.2, 3.1, 5.0, 2.5, "② Surrogate models",  GREEN)
group_label(ax, 5.5, 1.0, 8.3, 7.7, "③ ISTP pipeline",     BLUE)

# Data collection row
box(ax, 0.4, 6.5, 2.0, 1.0,
    "FastF1 API",
    "Lap times, positions,\ntyres, pit events",
    fill="#2B6CB0")
box(ax, 2.6, 6.5, 2.4, 1.0,
    "Championship standings",
    "Points, positions\nper round",
    fill="#2B6CB0")
box(ax, 0.4, 5.3, 2.0, 1.0,
    "Circuit parameters",
    "κ, pit loss,\nSC probability",
    fill="#2B6CB0")
box(ax, 2.6, 5.3, 2.4, 1.0,
    "Master laps",
    "One row per lap per\ndriver, all seasons",
    fill="#2B6CB0")

arrow(ax, 1.4, 6.5, 1.4, 6.3)
arrow(ax, 3.8, 6.5, 3.8, 6.3)
arrow(ax, 2.4, 5.8, 2.6, 5.8)

# Surrogate models
box(ax, 0.4, 3.5, 2.0, 1.2,
    "Lap-time model",
    "LightGBM · RMSE=0.607s\nR²=0.930",
    fill=GREEN)
box(ax, 2.6, 3.5, 2.4, 1.2,
    "Overtake model",
    "LightGBM + isotonic cal.\nAUC=0.937",
    fill=GREEN)

arrow(ax, 1.4, 5.3, 1.4, 4.7)
arrow(ax, 3.8, 5.3, 3.8, 4.7)

# ISTP pipeline — vertical flow
box(ax, 5.7, 7.2, 5.9, 1.1,
    "Decision-point detection",
    "BLOCK · EARLY_PIT · FASTEST_LAP · SC_STAY_OUT · STRATEGY_SPLIT · TEAM_ORDERS",
    fill=BLUE)
box(ax, 5.7, 5.6, 5.9, 1.3,
    "Monte Carlo counterfactual simulation",
    "50 runs × branch · lap-time + overtake surrogates\nDeltaConstructors · DeltaDrivers per branch",
    fill=BLUE)
box(ax, 5.7, 4.0, 5.9, 1.3,
    "ISTP interval recovery",
    "Z(TP) = TP·DC + (1−TP)·DD  swept TP∈[0,1]\nε=0.3 tolerance · [TP_low, TP_high] per decision",
    fill=BLUE)
box(ax, 5.7, 2.4, 5.9, 1.3,
    "Base table",
    "1,095 decision points · 798 with ISTP\nChampionship state + race context features",
    fill=BLUE)
box(ax, 5.7, 1.0, 5.9, 1.1,
    "Statistical analysis",
    "Feature selection · ML benchmarks · Interval-censored MLE",
    fill=SLATE)

arrow(ax, 8.65, 7.2, 8.65, 6.9)
arrow(ax, 8.65, 5.6, 8.65, 5.3)
arrow(ax, 8.65, 4.0, 8.65, 3.7)  
arrow(ax, 8.65, 2.4, 8.65, 2.1)

# Feed from master laps and surrogates into pipeline
arrow(ax, 5.0, 5.8, 5.7, 6.6)   # master laps → detection
arrow(ax, 2.4, 4.1, 5.7, 5.9)   # lap-time → simulation
arrow(ax, 5.0, 4.1, 5.7, 5.9)   # overtake → simulation

ax.set_title("ISTP Recovery Pipeline Overview",
             fontsize=13, fontweight="bold", color=DARK, pad=10)

fig.tight_layout()
fig.savefig(OUT / "fig_pipeline_flowchart.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  ✓ fig_pipeline_flowchart.png")


# ══════════════════════════════════════════════════════════════════════════
# FIG 3.2 — Lap-time model: predicted vs actual
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 3.2: lap-time scatter...")

if not LAPTIME_MODEL_PATH.exists():
    print(f"  ✗ Model not found at {LAPTIME_MODEL_PATH}")
    print(f"    Update LAPTIME_MODEL_PATH at the top of this script.")
elif not MASTER_LAPS_PATH.exists():
    print(f"  ✗ Master laps not found at {MASTER_LAPS_PATH}")
    print(f"    Update MASTER_LAPS_PATH at the top of this script.")
else:
    with open(LAPTIME_MODEL_PATH, "rb") as f:
        laptime_model = pickle.load(f)

    laps = pd.read_csv(MASTER_LAPS_PATH)

    # ── Reconstruct test set ──────────────────────────────────────────────
    # Test set = last 15% of races by season (same split as training)
    laps = laps[laps[LAPTIME_TARGET_COL].notna()].copy()
    laps = laps[~laps["Compound"].isin(["INTERMEDIATE", "WET"])].copy()

    # Use the last season as the test set if no explicit split flag exists
    if "split" in laps.columns:
        test = laps[laps["split"] == "test"].copy()
    else:
        # Fallback: use the most recent season as test
        test_season = laps[SEASON_COL].max()
        test = laps[laps[SEASON_COL] == test_season].copy()
        print(f"  No 'split' column found — using Season {test_season} as test set")

    # Get the features the model expects
    feature_cols = laptime_model.feature_name_ if hasattr(laptime_model, "feature_name_") \
                   else laptime_model.booster_.feature_name()
    feature_cols = [c for c in feature_cols if c in test.columns]

    X_test = test[feature_cols].values
    y_true = test[LAPTIME_TARGET_COL].values
    y_pred = laptime_model.predict(X_test)

    residuals = y_pred - y_true
    rmse = np.sqrt(np.mean(residuals ** 2))
    r2   = 1 - np.sum(residuals**2) / np.sum((y_true - y_true.mean())**2)

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))

    compounds = test[COMPOUND_COL].fillna("UNKNOWN").values
    for comp in ["SOFT", "MEDIUM", "HARD"]:
        mask = compounds == comp
        if mask.sum() > 0:
            ax.scatter(y_true[mask], y_pred[mask],
                       c=COMPOUND_COLORS.get(comp, SLATE),
                       s=6, alpha=0.35, label=comp, rasterized=True)

    # Diagonal reference line
    lo = max(y_true.min(), y_pred.min()) - 0.5
    hi = min(y_true.max(), y_pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color=DARK, linewidth=1.2,
            linestyle="--", alpha=0.7, label="Perfect prediction")

    ax.set_xlabel("Actual Lap Time (s)", fontsize=11)
    ax.set_ylabel("Predicted Lap Time (s)", fontsize=11)
    ax.set_title("Lap-Time Surrogate Model: Predicted vs. Actual\n"
             "Held-out test set, dry compounds only", fontsize=11)
    ax.legend(fontsize=9, markerscale=2)
    ax.text(0.04, 0.95,
            f"RMSE = {rmse:.3f} s\nR² = {r2:.3f}\nn = {len(y_true):,}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=LIGHT, alpha=0.9))

    fig.tight_layout()
    fig.savefig(OUT / "fig_laptime_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ fig_laptime_scatter.png  (RMSE={rmse:.3f}, R²={r2:.3f}, n={len(y_true):,})")


# ══════════════════════════════════════════════════════════════════════════
# FIG 3.3 — Overtake model calibration curve
# ══════════════════════════════════════════════════════════════════════════
print("Generating Fig 3.3: overtake calibration curve...")

if not OVERTAKE_MODEL_PATH.exists():
    print(f"  ✗ Model not found at {OVERTAKE_MODEL_PATH}")
    print(f"    Update OVERTAKE_MODEL_PATH at the top of this script.")
else:
    with open(OVERTAKE_MODEL_PATH, "rb") as f:
        overtake_obj = pickle.load(f)

    # The model may be stored as a dict with calibrated + uncalibrated,
    # or as a plain classifier, or as a sklearn Pipeline.
    # Handle the common cases:
    if isinstance(overtake_obj, dict):
        # e.g. {"model": lgbm, "calibrated": CalibratedClassifierCV, "features": [...]}
        calibrated   = overtake_obj.get("calibrated", overtake_obj.get("model"))
        uncalibrated = overtake_obj.get("model", overtake_obj.get("base_model"))
        feature_cols = overtake_obj.get("features", None)
    else:
        calibrated   = overtake_obj
        uncalibrated = None
        feature_cols = None

    # Load overtake data
    if OVERTAKE_DATA_PATH and Path(OVERTAKE_DATA_PATH).exists():
        ov = pd.read_csv(OVERTAKE_DATA_PATH)
    elif MASTER_LAPS_PATH.exists():
        print("  Reconstructing overtake dataset from master_laps.csv...")
        laps_all = pd.read_csv(MASTER_LAPS_PATH)
        # Close-following rows: chaser within 3 s of leader
        # Identify by GapToAhead < 3.0 and actual position column
        if "GapToAhead" in laps_all.columns:
            ov = laps_all[laps_all["GapToAhead"].between(0.01, 3.0)].copy()
        else:
            print("  ✗ Cannot reconstruct overtake dataset — GapToAhead column missing.")
            print("    Set OVERTAKE_DATA_PATH to your saved overtake dataset.")
            ov = None
    else:
        ov = None

    if ov is not None and OVERTAKE_TARGET_COL in ov.columns:
        y_true_ov = ov[OVERTAKE_TARGET_COL].values.astype(int)

        if feature_cols is None:
            # Try to get from model
            try:
                feature_cols = calibrated.feature_names_in_.tolist()
            except AttributeError:
                try:
                    feature_cols = calibrated.estimator.feature_name_()
                except Exception:
                    print("  ✗ Cannot determine feature columns for overtake model.")
                    print("    Add a 'features' key to your saved model dict.")
                    feature_cols = []

        if feature_cols:
            feat_present = [c for c in feature_cols if c in ov.columns]
            X_ov = ov[feat_present].values

            prob_cal = calibrated.predict_proba(X_ov)[:, 1]
            auc_cal  = roc_auc_score(y_true_ov, prob_cal)

            # ── Plot ──────────────────────────────────────────────────────
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # Panel A: Calibration curve
            ax = axes[0]
            frac_pos_cal, mean_pred_cal = calibration_curve(
                y_true_ov, prob_cal, n_bins=10, strategy="quantile")
            ax.plot([0, 1], [0, 1], "--", color=DARK, alpha=0.6,
                    linewidth=1.2, label="Perfect calibration")
            ax.plot(mean_pred_cal, frac_pos_cal, "o-",
                    color=BLUE, linewidth=2, markersize=7,
                    label=f"Calibrated model  (AUC={auc_cal:.3f})")

            if uncalibrated is not None:
                try:
                    prob_raw = uncalibrated.predict_proba(X_ov)[:, 1]
                    auc_raw  = roc_auc_score(y_true_ov, prob_raw)
                    frac_pos_raw, mean_pred_raw = calibration_curve(
                        y_true_ov, prob_raw, n_bins=10, strategy="quantile")
                    ax.plot(mean_pred_raw, frac_pos_raw, "s--",
                            color=AMBER, linewidth=1.5, markersize=6, alpha=0.8,
                            label=f"Raw model  (AUC={auc_raw:.3f})")
                except Exception:
                    pass

            ax.set_xlabel("Mean predicted probability", fontsize=10)
            ax.set_ylabel("Fraction of actual overtakes", fontsize=10)
            ax.set_title("A)  Calibration curve", fontsize=11)
            ax.legend(fontsize=8)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)

            # Panel B: Predicted probability distribution by outcome
            ax2 = axes[1]
            ax2.hist(prob_cal[y_true_ov == 0], bins=30, density=True,
                     alpha=0.6, color=AMBER,  label="No overtake", range=(0, 1))
            ax2.hist(prob_cal[y_true_ov == 1], bins=30, density=True,
                     alpha=0.6, color=GREEN,  label="Overtake",    range=(0, 1))
            ax2.set_xlabel("Predicted overtake probability", fontsize=10)
            ax2.set_ylabel("Density", fontsize=10)
            ax2.set_title("B)  Predicted probability by outcome", fontsize=11)
            ax2.legend(fontsize=8)
            ax2.text(0.97, 0.97,
                     f"Overall overtake rate: {y_true_ov.mean():.1%}\n"
                     f"n = {len(y_true_ov):,}",
                     transform=ax2.transAxes, fontsize=9,
                     verticalalignment="top", horizontalalignment="right",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT, alpha=0.9))

            fig.suptitle("Overtake Surrogate Model Calibration\n"
                         "Isotonic calibration applied post-training",
                         fontsize=12, fontweight="bold")
            fig.tight_layout()
            fig.savefig(OUT / "fig_overtake_calibration.png",
                        dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  ✓ fig_overtake_calibration.png  (AUC={auc_cal:.3f})")
        else:
            print("  ✗ Skipped overtake plot — could not determine feature columns.")
    else:
        print("  ✗ Skipped overtake plot — no valid dataset found.")
        print("    Set OVERTAKE_DATA_PATH to your saved overtake evaluation CSV.")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print(f"Outputs saved to {OUT}/")
print("="*60)
for name in ["fig_pipeline_flowchart.png",
             "fig_laptime_scatter.png",
             "fig_overtake_calibration.png"]:
    p = OUT / name
    print(f"  {'✓' if p.exists() else '✗'}  {name}")