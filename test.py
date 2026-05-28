"""
make_results_figures.py
=======================
Generates the results-chapter figures for the thesis, in UGent house
colours, saved as 300-dpi PNGs into calibration/results/.

Run from the project root:

    python make_results_figures.py

Figures produced:
  fig_4_2_lasso_path_midpoint.png   §4.2  Lasso regularisation path (midpoint)
  fig_4_3_lasso_path_width.png      §4.2  Lasso regularisation path (width)
  fig_ml_benchmark_r2.png           §4.3  cross-validated R² by model & target
  fig_regression_forest.png         §4.4  interval-censored coefficients + 95% CI
  fig_decision_type_revelation.png  §4.5  rationalisable / informative by type
  fig_mutual_information.png        §4.2  (bonus) MI scores by feature & target

Inputs (relative to project root):
  calibration/features.csv                       [Lasso paths, MI]
  calibration/results/ml_results_midpoint.csv     [ML benchmark]
  calibration/results/ml_results_width.csv        [ML benchmark]
  calibration/regression_results.csv              [forest plot]
  calibration/base_table.csv                      [decision-type figure]

Any missing input simply skips that one figure; the rest still render.

NOTE on §4.2: features.csv holds the 12 FINAL features. The thesis §4.2
text describes selection over 37 candidates, so these Lasso/MI figures
illustrate the final feature set, not the original 37-feature stage.
"""

import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

# ── paths ────────────────────────────────────────────────────────────────────
# ── locate the calibration/ directory (works whether this script sits at the
#    project root OR inside calibration/ next to the other generate_*.py) ──────
def _find_calibration():
    here = Path(__file__).resolve().parent
    markers = ("base_table.csv", "regression_results.csv", "features.csv")
    candidates = [
        here / "calibration",          # script at project root
        here,                          # script inside calibration/
        here.parent / "calibration",
        here.parent,
    ]
    for c in candidates:
        if any((c / m).exists() for m in markers) or (c / "results").is_dir():
            return c.resolve()
    return (here / "calibration").resolve()   # fall back to original assumption

CAL  = _find_calibration()
ROOT = CAL.parent
RES  = CAL / "results"
RES.mkdir(parents=True, exist_ok=True)
print(f"Project root : {ROOT}")
print(f"calibration/ : {CAL}")

# ── UGent house style ────────────────────────────────────────────────────────
UGENT_BLUE   = "#1E64C8"     # primary — midpoint target / significant
UGENT_YELLOW = "#FFD200"     # accent  — width target / informative
INK          = "#1A202C"
GRAY         = "#9AA5B1"     # non-significant
SOFT         = "#CBD5E0"
GRIDC        = "#EDF1F6"

# 12-colour palette for the Lasso paths (UGent blue leads)
PALETTE = ["#1E64C8", "#E8541E", "#2BAE66", "#9B51E0", "#E0A800",
           "#0FB5BA", "#D64550", "#5B8C5A", "#B5179E", "#3A6EA5",
           "#E07A5F", "#6C757D"]

# blue (low feature value) → pale → yellow (high) — for SHAP beeswarms
UGENT_CMAP = LinearSegmentedColormap.from_list(
    "ugent", [UGENT_BLUE, "#E8ECF2", UGENT_YELLOW])

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor":     SOFT,
    "axes.labelcolor":    INK,
    "axes.titlecolor":    INK,
    "text.color":         INK,
    "xtick.color":        INK,
    "ytick.color":        INK,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
})

FEATURES = [
    "RaceFraction", "laps_remaining_frac", "season_progress",
    "drv_pts_gap_norm", "intra_drv_gap_norm",
    "drv_battle_tight", "con_battle_tight", "late_con_tight",
    "d1own_on_hard", "type_FASTEST_LAP", "type_STRATEGY_SPLIT",
    "drv_pos_gap",
]

written = []

def rd(path):
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot read {path}")

def save(fig, name):
    out = RES / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    written.append(out)
    print(f"  wrote {out}")

def skip(name, reason):
    print(f"  [skip {name}] — {reason}")

# ─────────────────────────────────────────────────────────────────────────────
# §4.2  Lasso regularisation paths  (Figures 4.2 & 4.3)
# ─────────────────────────────────────────────────────────────────────────────
def lasso_paths():
    fp = CAL / "features.csv"
    if not fp.exists():
        skip("Lasso paths", "calibration/features.csv not found")
        return
    try:
        from sklearn.linear_model import lasso_path
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        skip("Lasso paths", "scikit-learn not installed")
        return

    df    = rd(fp)
    feats = [f for f in FEATURES if f in df.columns]
    clean = df.dropna(subset=feats + ["TP_low", "TP_high"])
    X     = StandardScaler().fit_transform(clean[feats].astype(float))
    targets = {
        "midpoint": (("4_2", "interval midpoint"),
                     ((clean["TP_low"] + clean["TP_high"]) / 2).values),
        "width":    (("4_3", "interval width"),
                     (clean["TP_high"] - clean["TP_low"]).values),
    }

    for key, ((fignum, label), y) in targets.items():
        alphas, coefs, _ = lasso_path(X, y, n_alphas=60)
        fig, ax = plt.subplots(figsize=(9.2, 5.6))
        for i, f in enumerate(feats):
            ax.plot(alphas, coefs[i], color=PALETTE[i % len(PALETTE)],
                    lw=2.0, label=f)
        ax.set_xscale("log")
        ax.invert_xaxis()                       # strong penalty left → weak right
        ax.axhline(0, color=SOFT, lw=1)
        ax.set_xlabel("Lasso penalty  α   (log scale — regularisation weakens →)")
        ax.set_ylabel(f"Standardised coefficient  ({label})")
        ax.set_title(f"Figure {fignum.replace('_', '.')}  "
                     f"Lasso regularisation path — {label}",
                     fontsize=12, fontweight="bold", pad=12)
        ax.legend(ncol=1, fontsize=8.5, frameon=False,
                  loc="upper left", bbox_to_anchor=(1.015, 1.0),
                  title="feature", title_fontsize=9)
        fig.tight_layout()
        save(fig, f"fig_{fignum}_lasso_path_{key}.png")

# ─────────────────────────────────────────────────────────────────────────────
# §4.3  ML benchmark — cross-validated R² by model and target
# ─────────────────────────────────────────────────────────────────────────────
def ml_benchmark():
    mp = RES / "ml_results_midpoint.csv"
    wp = RES / "ml_results_width.csv"
    if not (mp.exists() and wp.exists()):
        skip("ML benchmark", "ml_results_midpoint.csv / ml_results_width.csv "
                             "not found in calibration/results/")
        return

    rm, rw = rd(mp), rd(wp)

    def names(df):
        if "Model" in df.columns:
            return df["Model"].astype(str).tolist()
        if df.columns[0].lower() in ("", "unnamed: 0", "index", "model"):
            return df.iloc[:, 0].astype(str).tolist()
        return df.index.astype(str).tolist()

    models = names(rm)
    mid, mid_sd = rm["R2_mean"].values, rm["R2_std"].values
    wid, wid_sd = rw["R2_mean"].values, rw["R2_std"].values

    x  = np.arange(len(models))
    bw = 0.38
    fig, ax = plt.subplots(figsize=(11.2, 5.8))

    err = dict(ecolor=INK, elinewidth=1.1, capsize=3.5, capthick=1.1)
    ax.bar(x - bw/2, mid, bw, yerr=mid_sd, color=UGENT_BLUE,
           label="Interval midpoint", error_kw=err, zorder=3)
    ax.bar(x + bw/2, wid, bw, yerr=wid_sd, color=UGENT_YELLOW,
           label="Interval width", error_kw=err, zorder=3,
           edgecolor="#E0A800", linewidth=0.6)

    ax.axhline(0, color=INK, lw=1.3, zorder=2)
    ax.grid(axis="y", color=GRIDC, lw=1, zorder=0)
    ax.set_axisbelow(True)

    # value labels placed clear of the error-bar caps
    pad = 0.012
    for xi, v, sd in list(zip(x - bw/2, mid, mid_sd)) + \
                     list(zip(x + bw/2, wid, wid_sd)):
        if v >= 0:
            ypos, va = v + sd + pad, "bottom"
        else:
            ypos, va = v - sd - pad, "top"
        ax.text(xi, ypos, f"{v:+.3f}", ha="center", va=va,
                fontsize=7.5, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("Cross-validated R²   (GroupKFold, k = 5)")
    ax.set_title("Benchmark model performance by target  —  "
                 "R² ± 1 SD across folds",
                 fontsize=12, fontweight="bold", pad=12)
    lo = min(mid.min()-mid_sd.max(), wid.min()-wid_sd.max())
    hi = max(mid.max()+mid_sd.max(), wid.max()+wid_sd.max())
    ax.set_ylim(lo - 0.03, hi + 0.05)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_ml_benchmark_r2.png")

# ─────────────────────────────────────────────────────────────────────────────
# §4.4  Interval-censored regression — coefficients with 95% credible intervals
# ─────────────────────────────────────────────────────────────────────────────
def forest():
    rp = CAL / "regression_results.csv"
    if not rp.exists():
        skip("regression forest", "calibration/regression_results.csv not found")
        return

    reg = rd(rp).set_index("parameter")
    present = [f for f in FEATURES if f in reg.index]
    reg = reg.reindex(present)

    ys = np.arange(len(present))[::-1]          # first feature at the top
    fig, ax = plt.subplots(figsize=(8.6, 6.6))

    ax.axvline(0, color=INK, ls=(0, (2, 2)), lw=1.4, zorder=1)
    for yi, (_, r) in zip(ys, reg.iterrows()):
        lo, hi, mu = r["q025"], r["q975"], r["mean"]
        sig = (lo > 0) or (hi < 0)
        c   = UGENT_BLUE if sig else GRAY
        ax.hlines(yi, lo, hi, color=c, lw=2.6, zorder=2)
        ax.plot([lo, hi], [yi, yi], "|", color=c, ms=9, mew=2.2, zorder=3)
        ax.plot(mu, yi, "o", color=c, ms=9, zorder=4,
                markeredgecolor="white", markeredgewidth=1.1)

    ax.set_xlim(-4, 4)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks(ys)
    ax.set_yticklabels(present, fontsize=10)
    ax.set_ylim(-0.8, len(present) - 0.2)
    ax.set_xlabel("Coefficient  (logit scale)")
    ax.set_title("Figure 4.6  Interval-censored regression — "
                 "posterior mean and 95% credible interval",
                 fontsize=12, fontweight="bold", pad=12)
    # faint horizontal guide per row, no vertical grid
    for yi in ys:
        ax.axhline(yi, color=GRIDC, lw=1, zorder=0)

    ax.legend(handles=[
        Patch(facecolor=UGENT_BLUE, label="95% CI excludes 0"),
        Patch(facecolor=GRAY,       label="95% CI includes 0"),
    ], frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_regression_forest.png")

# ─────────────────────────────────────────────────────────────────────────────
# §4.5  Decision type — rationalisable vs informative
# ─────────────────────────────────────────────────────────────────────────────
def revelation():
    bp = CAL / "base_table.csv"
    if not bp.exists():
        skip("decision-type figure", "calibration/base_table.csv not found")
        return

    base = rd(bp).copy()
    base["width"] = base["TP_high"] - base["TP_low"]
    eps = 1e-9

    rows = []
    for t, sub in base.groupby("Type"):
        n    = len(sub)
        hpct = 100 * sub["HasISTP"].sum() / n
        ipct = 100 * ((sub["HasISTP"]) &
                      (sub["width"] < 1 - eps)).sum() / n
        rows.append((t, hpct, ipct))
    rows.sort(key=lambda r: -r[1])               # tallest bar first
    types  = [r[0] for r in rows]
    rate_h = np.array([r[1] for r in rows])
    rate_i = np.array([r[2] for r in rows])

    x = np.arange(len(types))
    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    ax.grid(axis="y", color=GRIDC, lw=1, zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x, rate_h, 0.66, color=UGENT_BLUE, zorder=3,
           label="Rationalisable  (non-empty ISTP, width ≤ 1)")
    ax.bar(x, rate_i, 0.34, color=UGENT_YELLOW, zorder=4,
           edgecolor="#E0A800", linewidth=0.6,
           label="Informative  (width < 1)")

    for xi, h, i in zip(x, rate_h, rate_i):
        # blue-bar label: inside the bar, near the top, white
        ax.text(xi, h - 2.4, f"{h:.0f}%", ha="center", va="top",
                fontsize=10, color="white", fontweight="bold")
        # informative label: just above the yellow bar (on blue ground), white
        ax.text(xi, i + 1.6, f"{i:.0f}%", ha="center", va="bottom",
                fontsize=9.5, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(types, rotation=15, ha="right")
    ax.set_ylabel("Share of decision points of that type  (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Preference revelation by decision type",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_decision_type_revelation.png")

# ─────────────────────────────────────────────────────────────────────────────
# §4.2  (bonus)  Mutual information by feature and target
# ─────────────────────────────────────────────────────────────────────────────
def mutual_info():
    fp = CAL / "features.csv"
    if not fp.exists():
        skip("MI figure", "calibration/features.csv not found")
        return
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        skip("MI figure", "scikit-learn not installed")
        return

    df    = rd(fp)
    feats = [f for f in FEATURES if f in df.columns]
    clean = df.dropna(subset=feats + ["TP_low", "TP_high"])
    X     = clean[feats].astype(float).values
    mid   = ((clean["TP_low"] + clean["TP_high"]) / 2).values
    width = (clean["TP_high"] - clean["TP_low"]).values

    mi_m = mutual_info_regression(X, mid,   n_neighbors=5, random_state=0)
    mi_w = mutual_info_regression(X, width, n_neighbors=5, random_state=0)

    order = np.argsort(mi_m)                       # ascending → biggest on top
    feats = [feats[i] for i in order]
    mi_m, mi_w = mi_m[order], mi_w[order]

    y  = np.arange(len(feats))
    bh = 0.38
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    ax.grid(axis="x", color=GRIDC, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.barh(y + bh/2, mi_m, bh, color=UGENT_BLUE,  zorder=3,
            label="Interval midpoint")
    ax.barh(y - bh/2, mi_w, bh, color=UGENT_YELLOW, zorder=3,
            edgecolor="#E0A800", linewidth=0.6, label="Interval width")
    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=10)
    ax.set_xlabel("Mutual information with target  (k = 5 nearest neighbours)")
    ax.set_title("Mutual information by feature and target",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_mutual_information.png")

# ─────────────────────────────────────────────────────────────────────────────
# §3.5 / §3.6  SHAP — surrogate-model explanations
# ─────────────────────────────────────────────────────────────────────────────
def _tree_model(models_dict, best_name):
    """Return a tree-based model from the bundle, suitable for TreeExplainer."""
    def is_tree(m):
        t = type(m).__name__.lower()
        return any(k in t for k in
                   ("lgb", "lightgbm", "xgb", "boost", "forest", "tree", "catboost"))
    best = models_dict.get(best_name, {})
    bm   = best.get("model") if isinstance(best, dict) else best
    if bm is not None and is_tree(bm):
        return bm, best_name
    for k, v in models_dict.items():               # otherwise scan for any tree
        m = v.get("model") if isinstance(v, dict) else v
        if m is not None and is_tree(m):
            return m, k
    return bm, best_name                            # fall back (may fail)

def _shap_summary(sv, X, title, fname, max_display):
    import shap
    if isinstance(sv, list):                        # binary classifier → list
        sv = sv[1] if len(sv) > 1 else sv[0]
    if hasattr(sv, "ndim") and sv.ndim == 3:        # newer shap → 3-D array
        sv = sv[:, :, -1]
    shap.summary_plot(sv, X, show=False, cmap=UGENT_CMAP,
                      max_display=max_display, plot_size=(8.8, 6.4))
    fig = plt.gcf()
    plt.title(title, fontsize=12, fontweight="bold", pad=14)
    fig.tight_layout()
    save(fig, fname)

def shap_laptime():
    import pickle
    pkl  = ROOT / "models" / "laptime_model.pkl"
    data = ROOT / "data"   / "laptime_model_dataset.csv"
    if not pkl.exists() or not data.exists():
        skip("SHAP lap-time", "models/laptime_model.pkl or "
                              "data/laptime_model_dataset.csv not found")
        return
    try:
        import shap
    except ImportError:
        skip("SHAP lap-time", "shap not installed  —  pip install shap")
        return

    bundle = pickle.load(open(pkl, "rb"))
    model, used = _tree_model(bundle["models"], bundle["best_model_name"])
    feats = list(bundle["all_features"])
    le    = bundle.get("label_encoders", {})

    df = pd.read_csv(data, low_memory=False)
    for col, enc in le.items():                     # rebuild *_enc columns
        if col in df.columns:
            mapping = {c: i for i, c in enumerate(enc.classes_)}
            df[f"{col}_enc"] = (df[col].astype(str).fillna("UNK")
                                       .map(mapping).fillna(0))

    missing = [f for f in feats if f not in df.columns]
    if missing:
        skip("SHAP lap-time", f"dataset missing model features: {missing[:5]}")
        return

    sub = df[df["Split"] == "test"] if "Split" in df.columns else df
    sub = sub.dropna(subset=feats)
    if len(sub) == 0:
        skip("SHAP lap-time", "no complete test rows after NaN drop")
        return
    X = sub[feats]
    if len(X) > 2000:
        X = X.sample(2000, random_state=0)

    try:
        sv = shap.TreeExplainer(model).shap_values(X)
    except Exception as e:
        skip("SHAP lap-time", f"TreeExplainer failed ({e})")
        return
    _shap_summary(sv, X, f"SHAP — lap-time surrogate model ({used})",
                  "fig_shap_laptime.png", max_display=15)

def shap_overtake():
    import pickle
    pkl  = ROOT / "models" / "overtake_model.pkl"
    data = ROOT / "data"   / "overtake_dataset.csv"
    if not pkl.exists() or not data.exists():
        skip("SHAP overtake", "models/overtake_model.pkl or "
                              "data/overtake_dataset.csv not found")
        return
    try:
        import shap
    except ImportError:
        skip("SHAP overtake", "shap not installed  —  pip install shap")
        return

    bundle = pickle.load(open(pkl, "rb"))
    model, used = _tree_model(bundle["models"], bundle["best_model_name"])
    feats = list(bundle["features"])

    df = pd.read_csv(data, low_memory=False)
    missing = [f for f in feats if f not in df.columns]
    if missing:
        skip("SHAP overtake", f"dataset missing model features: {missing}")
        return
    sub = df[df["Split"] == "test"] if "Split" in df.columns else df
    X = sub[feats].fillna(0)
    if len(X) > 2000:
        X = X.sample(2000, random_state=0)

    try:
        sv = shap.TreeExplainer(model).shap_values(X)
    except Exception as e:
        skip("SHAP overtake", f"TreeExplainer failed ({e})")
        return
    _shap_summary(sv, X, f"SHAP — overtake surrogate model ({used})",
                  "fig_shap_overtake.png", max_display=len(feats))

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating results-chapter figures →", RES)
    lasso_paths()
    ml_benchmark()
    forest()
    revelation()
    mutual_info()
    shap_laptime()
    shap_overtake()
    print(f"\nDone. {len(written)} figure(s) written.")
    for w in written:
        print(f"  {w}")