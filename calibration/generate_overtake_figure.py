"""
generate_overtake_figure.py
===========================
Generates Figure 3.3 — Overtake model evaluation:
  Panel A: ROC curve with AUC + performance stats at optimal threshold
  Panel B: Calibration curve (raw vs isotonic-calibrated vs perfect)

Run from project root:
  python calibration/generate_overtake_figure.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc, accuracy_score, confusion_matrix
from sklearn.calibration import calibration_curve

BASE = Path(__file__).resolve().parent.parent
OUT  = BASE / "calibration" / "results"
OUT.mkdir(exist_ok=True)

BLUE  = "#1E64C8"
DARK  = "#2D3748"
SLATE = "#718096"
LIGHT = "#EBF4FF"
RED   = "#E53E3E"
GREEN = "#38A169"
AMBER = "#D69E2E"

plt.rcParams.update({
    "font.family":     "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": DARK,
    "xtick.color":     DARK,
    "ytick.color":     DARK,
    "text.color":      DARK,
})

# ── 1. Load model ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 — Loading overtake model")
print("="*60)

with open(BASE / "models" / "overtake_model.pkl", "rb") as f:
    bundle = pickle.load(f)

best_name  = bundle["best_model_name"]
features   = bundle["features"]
calibrator = bundle["calibrator"]

# Extract the actual model object (handle both plain model and dict wrapper)
raw_model_entry = bundle["models"][best_name]
if isinstance(raw_model_entry, dict):
    model = raw_model_entry.get("model", raw_model_entry)
else:
    model = raw_model_entry

print(f"  Best model:  {best_name}")
print(f"  Features:    {features}")
print(f"  Calibrator:  {type(calibrator).__name__}")

# ── 2. Load dataset ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 — Loading overtake dataset")
print("="*60)

df = pd.read_csv(BASE / "data" / "overtake_dataset.csv")
print(f"  Total rows:  {len(df):,}")
print(f"  Split breakdown: {df['Split'].value_counts().to_dict()}")
print(f"  Overtake rate (all): {df['OvertakeOccurred'].mean():.3f}")

test = df[df["Split"] == "test"].copy()
print(f"  Test rows:   {len(test):,}")
print(f"  Overtake rate (test): {test['OvertakeOccurred'].mean():.3f}")

y_true = test["OvertakeOccurred"].values.astype(int)

# ── 3. Predict ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3 — Generating predictions")
print("="*60)

feat_cols = [f for f in features if f in test.columns]
missing   = [f for f in features if f not in test.columns]
if missing:
    print(f"  Missing features (filled 0): {missing}")

X_test = test[feat_cols].fillna(0)

# Raw (uncalibrated) probabilities
try:
    raw_probs = model.predict_proba(X_test)[:, 1]
except AttributeError:
    raw_probs = model.predict(X_test)
    raw_probs = np.clip(raw_probs, 0, 1)

# Calibrated probabilities
cal_probs = calibrator.predict(raw_probs)
cal_probs = np.clip(cal_probs, 0, 1)

print(f"  Raw prob range:  [{raw_probs.min():.4f}, {raw_probs.max():.4f}]")
print(f"  Cal prob range:  [{cal_probs.min():.4f}, {cal_probs.max():.4f}]")
print(f"  Mean raw prob:   {raw_probs.mean():.4f}")
print(f"  Mean cal prob:   {cal_probs.mean():.4f}")
print(f"  Actual rate:     {y_true.mean():.4f}")

# ── 4. ROC + optimal threshold stats ─────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 — ROC curve and threshold stats")
print("="*60)

fpr_raw, tpr_raw, thresh_raw = roc_curve(y_true, raw_probs)
fpr_cal, tpr_cal, thresh_cal = roc_curve(y_true, cal_probs)
auc_raw = auc(fpr_raw, tpr_raw)
auc_cal = auc(fpr_cal, tpr_cal)

print(f"  AUC (raw):        {auc_raw:.4f}")
print(f"  AUC (calibrated): {auc_cal:.4f}")

# Optimal threshold: maximise Youden's J = TPR - FPR
j_cal   = tpr_cal - fpr_cal
opt_idx = np.argmax(j_cal)
opt_thr = thresh_cal[opt_idx]
opt_tpr = tpr_cal[opt_idx]
opt_fpr = fpr_cal[opt_idx]

y_pred_opt = (cal_probs >= opt_thr).astype(int)
acc  = accuracy_score(y_true, y_pred_opt)
cm   = confusion_matrix(y_true, y_pred_opt)
tn, fp, fn, tp_count = cm.ravel()
fnr  = fn / (fn + tp_count) if (fn + tp_count) > 0 else 0.0
fpr_at_opt = fp / (fp + tn)   if (fp + tn) > 0 else 0.0

print(f"\n  Optimal threshold (Youden J): {opt_thr:.4f}")
print(f"  At optimal threshold:")
print(f"    Accuracy:          {acc:.4f}")
print(f"    False Positive Rate: {fpr_at_opt:.4f}  ({fp} / {fp+tn})")
print(f"    False Negative Rate: {fnr:.4f}  ({fn} / {fn+tp_count})")
print(f"    True Positive Rate:  {opt_tpr:.4f}")
print(f"  Confusion matrix:")
print(f"    TN={tn:,}  FP={fp:,}")
print(f"    FN={fn:,}  TP={tp_count:,}")

# ── 5. Calibration curve ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5 — Calibration curve")
print("="*60)

N_BINS = 10
frac_pos_raw, mean_pred_raw = calibration_curve(
    y_true, raw_probs, n_bins=N_BINS, strategy="quantile")
frac_pos_cal, mean_pred_cal = calibration_curve(
    y_true, cal_probs, n_bins=N_BINS, strategy="quantile")

print(f"  Calibration bins (calibrated model):")
print(f"  {'Pred prob':>10}  {'Actual rate':>12}  {'Diff':>8}")
for mp, fp2 in zip(mean_pred_cal, frac_pos_cal):
    print(f"  {mp:>10.4f}  {fp2:>12.4f}  {fp2-mp:>+8.4f}")

# Mean calibration error
mce_raw = np.mean(np.abs(frac_pos_raw - mean_pred_raw))
mce_cal = np.mean(np.abs(frac_pos_cal - mean_pred_cal))
print(f"\n  Mean calibration error (raw):        {mce_raw:.4f}")
print(f"  Mean calibration error (calibrated): {mce_cal:.4f}")

# ── 6. Plot ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 — Plotting")
print("="*60)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

# ── Panel A: ROC curve ────────────────────────────────────────────────────────
# Fill AUC area
ax1.fill_between(fpr_cal, tpr_cal, alpha=0.12, color=BLUE)

# Raw model (dashed, lighter)
ax1.plot(fpr_raw, tpr_raw, color=SLATE, linewidth=1.5,
         linestyle="--", alpha=0.7,
         label=f"Raw LightGBM  (AUC = {auc_raw:.3f})")

# Calibrated model (solid, prominent)
ax1.plot(fpr_cal, tpr_cal, color=BLUE, linewidth=2.5,
         label=f"Calibrated model  (AUC = {auc_cal:.3f})")

# Diagonal reference
ax1.plot([0, 1], [0, 1], color=DARK, linewidth=1.0,
         linestyle="dotted", alpha=0.5, label="Random classifier")

# Optimal threshold marker
ax1.scatter([opt_fpr], [opt_tpr], color=RED, s=90, zorder=6,
            edgecolors="white", linewidths=1.5,
            label=f"Optimal threshold (t = {opt_thr:.3f})")

# Stats annotation
stats_text = (
    f"At optimal threshold (t = {opt_thr:.3f}):\n"
    f"  Accuracy            =  {acc:.3f}\n"
    f"  False positive rate =  {fpr_at_opt:.3f}\n"
    f"  False negative rate =  {fnr:.3f}\n"
    f"  True positive rate  =  {opt_tpr:.3f}"
)
ax1.text(0.38, 0.18, stats_text,
         transform=ax1.transAxes, fontsize=8.5,
         verticalalignment="bottom",
         bbox=dict(boxstyle="round,pad=0.5",
                   facecolor=LIGHT, alpha=0.95, edgecolor=BLUE))

ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.02)
ax1.set_xlabel("False Positive Rate", fontsize=11)
ax1.set_ylabel("True Positive Rate", fontsize=11)
ax1.set_title("A)  ROC Curve", fontsize=11)
ax1.legend(fontsize=8.5, loc="lower right",
           framealpha=0.9, edgecolor="none")
ax1.set_aspect("equal")

# ── Panel B: Calibration curve ────────────────────────────────────────────────
ax2.plot([0, 1], [0, 1], color=DARK, linewidth=1.0,
         linestyle="dotted", alpha=0.6, label="Perfect calibration")

ax2.plot(mean_pred_raw, frac_pos_raw,
         "s--", color=AMBER, linewidth=1.5, markersize=7, alpha=0.8,
         label=f"Raw LightGBM  (MCE = {mce_raw:.3f})")

ax2.plot(mean_pred_cal, frac_pos_cal,
         "o-", color=BLUE, linewidth=2.2, markersize=8,
         label=f"Isotonic calibration  (MCE = {mce_cal:.3f})")

# Annotate each calibrated bin with its count
bin_counts = []
bin_edges  = np.percentile(cal_probs, np.linspace(0, 100, N_BINS + 1))
for i in range(N_BINS):
    mask = (cal_probs >= bin_edges[i]) & (cal_probs < bin_edges[i + 1])
    bin_counts.append(mask.sum())

for mp, fp2, n in zip(mean_pred_cal, frac_pos_cal, bin_counts):
    ax2.annotate(f"n={n:,}", (mp, fp2),
                 textcoords="offset points", xytext=(4, 6),
                 fontsize=7, color=SLATE)

ax2.set_xlim(-0.02, 0.55)
ax2.set_ylim(-0.02, 0.55)
ax2.set_xlabel("Mean Predicted Probability", fontsize=11)
ax2.set_ylabel("Fraction of Actual Overtakes", fontsize=11)
ax2.set_title("B)  Calibration Curve", fontsize=11)
ax2.legend(fontsize=8.5, loc="upper left",
           framealpha=0.9, edgecolor="none")
ax2.set_aspect("equal")

fig.suptitle(
    "Overtake Surrogate Model — Held-Out Test Set Evaluation\n"
    f"LightGBM classifier · {len(test):,} test observations · "
    f"isotonic calibration applied post-training",
    fontsize=11, fontweight="bold", color=DARK
)
fig.tight_layout()
fig.savefig(OUT / "fig_overtake_evaluation.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ fig_overtake_evaluation.png  →  {OUT}/")
print("\n" + "="*60)