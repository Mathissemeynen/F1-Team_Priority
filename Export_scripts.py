"""
verify_thesis_numbers.py   (v2)
===============================
Single script that prints every number cited in the thesis, computed
from the pipeline outputs.  Run from the project root:

    python verify_thesis_numbers.py

CHANGES IN v2
  - §4.4 / Appendix D now read the CORRECT files:
        calibration/regression_results.csv   (beta coefficients)
        calibration/regression_trace.nc      (sigma + MCMC diagnostics)
    The stale calibration/results/bayesian_samples.npz is IGNORED.
  - A final "OUTPUTS STILL NEEDED" section lists every file that was
    missing and explains how to produce it.

Files read (all relative to project root):
  calibration/base_table.csv
  calibration/features.csv                       [§4.2]
  calibration/results/ml_results_midpoint.csv    [§4.3]
  calibration/results/ml_results_width.csv       [§4.3]
  calibration/regression_results.csv             [§4.4 — beta table]
  calibration/regression_trace.nc                [§4.4 sigma + Appendix D]
  models/laptime_model.pkl  + data/laptime_model_dataset.csv   [§3.5]
  models/overtake_model.pkl + data/overtake_dataset.csv        [§3.6]
"""

import sys, os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAL  = ROOT / "calibration"
RES  = CAL / "results"
SEP  = "=" * 72

# Files that turned out to be missing — collected for the closing summary.
NEEDED = []   # list of (path, unlocks, how_to_produce)

FEATURES = [
    "RaceFraction", "laps_remaining_frac", "season_progress",
    "drv_pts_gap_norm", "intra_drv_gap_norm",
    "drv_battle_tight", "con_battle_tight", "late_con_tight",
    "d1own_on_hard", "type_FASTEST_LAP", "type_STRATEGY_SPLIT",
    "drv_pos_gap",
]

def sep(title=""):
    print("\n" + SEP)
    if title:
        print(f"  {title}")
        print(SEP)

def rd(path):
    p = Path(path)
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot read {p}")

def skip(reason):
    print(f"  [SKIP — {reason}]")

# ─────────────────────────────────────────────────────────────────────────────
# §3.1 / §3.9 / §4.1  base table
# ─────────────────────────────────────────────────────────────────────────────
sep("§3.1 / §3.9 / §4.1  BASE TABLE — DECISION POINTS & ISTP")

base_path = CAL / "base_table.csv"
base = None
if not base_path.exists():
    skip("calibration/base_table.csv not found")
    NEEDED.append((base_path, "§3.9, §4.1, §4.5 — every count in those sections",
                   "Run the pipeline through build_base_table.py"))
else:
    base = rd(base_path)
    n_dp    = len(base)
    n_races = base[["Season","Round"]].drop_duplicates().shape[0]
    seasons = sorted(base["Season"].unique())
    n_istp  = int(base["HasISTP"].sum())
    n_no    = n_dp - n_istp
    pct     = 100 * n_istp / n_dp

    print(f"  Decision points (base table) : {n_dp}")
    print(f"  Races                        : {n_races}")
    print(f"  Seasons covered              : {int(seasons[0])} – {int(seasons[-1])}"
          f"  ({len(seasons)} seasons)")
    print(f"  HasISTP = True               : {n_istp}  ({pct:.1f}%)")
    print(f"  HasISTP = False (dominated)  : {n_no}  ({100*n_no/n_dp:.1f}%)")
    print(f"  Rationalisation rate         : {pct:.1f}%")
    print()

    istp_rows = base[base["HasISTP"]].copy()
    istp_rows["width"] = istp_rows["TP_high"] - istp_rows["TP_low"]
    eps = 1e-9
    full  = int(((istp_rows["TP_low"]<=eps)&(istp_rows["TP_high"]>=1-eps)).sum())
    left  = int(((istp_rows["TP_low"]<=eps)&(istp_rows["TP_high"]< 1-eps)).sum())
    right = int(((istp_rows["TP_low"]> eps)&(istp_rows["TP_high"]>=1-eps)).sum())
    two   = int(((istp_rows["TP_low"]> eps)&(istp_rows["TP_high"]< 1-eps)).sum())
    ni = len(istp_rows)
    print(f"  [Table 4.1] Censoring structure (n = {ni} usable rows)")
    print(f"    Full-width [0,1]    : {full}  ({100*full/ni:.1f}%)")
    print(f"    Left-censored       : {left}  ({100*left/ni:.1f}%)")
    print(f"    Right-censored      : {right}  ({100*right/ni:.1f}%)")
    print(f"    Genuine two-sided   : {two}  ({100*two/ni:.1f}%)")
    print()
    w = istp_rows["width"]
    print(f"  ISTP width  mean={w.mean():.3f}  median={w.median():.3f}  "
          f"std={w.std():.3f}  min={w.min():.3f}  max={w.max():.3f}")
    strict = int((w < 1.0-eps).sum())
    print(f"  Obs with width < 1.0         : {strict}  ({100*strict/ni:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# §4.1  decision-type breakdown
# ─────────────────────────────────────────────────────────────────────────────
sep("§4.1  DECISION-TYPE BREAKDOWN")
if base is not None:
    print(f"  {'Type':18s} {'n':>5s} {'%total':>8s} {'wISTP':>7s} {'%istp':>7s}")
    for t, sub in base.groupby("Type"):
        n  = len(sub); wi = int(sub["HasISTP"].sum())
        print(f"  {t:18s} {n:5d} {100*n/n_dp:7.1f}% {wi:7d} {100*wi/n:6.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# §4.5  chi-square + conditional width
# ─────────────────────────────────────────────────────────────────────────────
sep("§4.5  CHI-SQUARE: decision type × HasISTP")
if base is not None:
    try:
        from scipy.stats import chi2_contingency
        ct = pd.crosstab(base["Type"], base["HasISTP"])
        chi2, p, dof, _ = chi2_contingency(ct)
        print(f"  chi2 = {chi2:.2f}   df = {dof}   p = {p:.3e}")
        print(f"  NOTE: this is type × HasISTP (rationalisable, width<=1).")
        print(f"        If §4.5 means type × informative (width<1), that is a")
        print(f"        DIFFERENT test — see below for that contingency table.")
        # Also run the width<1 version so both numbers are on the table
        iw = base[base["HasISTP"]].copy()
        iw["informative"] = (iw["TP_high"]-iw["TP_low"]) < 1.0-1e-9
        ct2 = pd.crosstab(iw["Type"], iw["informative"])
        chi2b, pb, dofb, _ = chi2_contingency(ct2)
        print(f"  [type × informative(width<1), HasISTP rows only]: "
              f"chi2 = {chi2b:.2f}  df = {dofb}  p = {pb:.3e}")
    except ImportError:
        skip("scipy not installed")

sep("§4.5  CONDITIONAL WIDTH BY TYPE  (informative, width < 1.0)")
if base is not None:
    iw = base[base["HasISTP"]].copy()
    iw["width"] = iw["TP_high"] - iw["TP_low"]
    inf = iw[iw["width"] < 1.0-1e-9]
    print(f"  {'Type':18s} {'n_informative':>14s} {'mean_width':>11s}")
    for t, sub in inf.groupby("Type"):
        print(f"  {t:18s} {len(sub):14d} {sub['width'].mean():11.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# §4.2  feature selection
# ─────────────────────────────────────────────────────────────────────────────
sep("§4.2  FEATURE SELECTION — MUTUAL INFORMATION & LASSO")
print("  CAVEAT: thesis §4.2 describes selection over 37 candidate features.")
print("  This script only sees features.csv = the 12 FINAL features. Of every")
print("  feature §4.2 names, only `type_BLOCK` is absent from the 12 — the rest")
print("  ARE in features.csv, so MI/Lasso below SHOULD be comparable to §4.2")
print("  except where type_BLOCK / other non-12 features are involved.")
print()

feat_path = CAL / "features.csv"
if not feat_path.exists():
    skip("calibration/features.csv not found")
    NEEDED.append((feat_path, "§4.2 MI/Lasso, and the §4.3 recompute fallback",
                   "Run calibration/build_features.py"))
else:
    try:
        from sklearn.feature_selection import mutual_info_regression
        from sklearn.linear_model import Lasso
        from sklearn.preprocessing import StandardScaler

        fdf = rd(feat_path)
        feats = [f for f in FEATURES if f in fdf.columns]
        clean = fdf.dropna(subset=feats + ["TP_low","TP_high"])
        X = clean[feats].values.astype(float)
        mid   = ((clean["TP_low"]+clean["TP_high"])/2).values
        width = (clean["TP_high"]-clean["TP_low"]).values

        mi_mid   = mutual_info_regression(X, mid,   n_neighbors=5, random_state=0)
        mi_width = mutual_info_regression(X, width, n_neighbors=5, random_state=0)
        print("  MI — MIDPOINT (top 5):")
        for i in np.argsort(mi_mid)[::-1][:5]:
            print(f"    {feats[i]:24s} {mi_mid[i]:.4f}")
        print("  MI — WIDTH (top 5):")
        for i in np.argsort(mi_width)[::-1][:5]:
            print(f"    {feats[i]:24s} {mi_width[i]:.4f}")

        Xs = StandardScaler().fit_transform(X)
        for tgt_name, tgt in [("midpoint", mid), ("width", width)]:
            print(f"  Lasso survivors ({tgt_name}, ~20 non-zero):")
            for a in np.logspace(-4, 0, 50):
                las = Lasso(alpha=a, max_iter=10000).fit(Xs, tgt)
                if (las.coef_ != 0).sum() <= 22:
                    for i,f in enumerate(feats):
                        if las.coef_[i] != 0:
                            print(f"    {f:24s} {las.coef_[i]:+.4f}")
                    break
    except ImportError:
        skip("scikit-learn not installed")

# ─────────────────────────────────────────────────────────────────────────────
# §4.3  ML benchmarks
# ─────────────────────────────────────────────────────────────────────────────
sep("§4.3  ML BENCHMARK RESULTS  (Table 4.2)")
mid_path   = RES / "ml_results_midpoint.csv"
width_path = RES / "ml_results_width.csv"
if mid_path.exists() and width_path.exists():
    rm = rd(mid_path); rw = rd(width_path)
    print(f"  {'Model':18s} {'Mid R²':>10s} {'±SD':>7s} {'Wid R²':>10s} {'±SD':>7s}")
    for (_, a), (_, b) in zip(rm.iterrows(), rw.iterrows()):
        name = a.get("Model", a.iloc[0] if len(a) else "?")
        print(f"  {str(name):18s} {a.get('R2_mean',np.nan):+10.3f} "
              f"{a.get('R2_std',np.nan):7.3f} {b.get('R2_mean',np.nan):+10.3f} "
              f"{b.get('R2_std',np.nan):7.3f}")
else:
    skip("ml_results_midpoint.csv / ml_results_width.csv not found")
    NEEDED.append((mid_path, "§4.3 Table 4.2 (R² for all 7 models)",
                   "Run the script that produced Table 4.2 (phase1_models.py "
                   "or equivalent); it should write both ml_results_*.csv"))
    print("  (These values DID match the thesis on your last run; the CSVs")
    print("   just were not present this time.)")

# ─────────────────────────────────────────────────────────────────────────────
# §4.4  Bayesian regression — CORRECT sources
# ─────────────────────────────────────────────────────────────────────────────
sep("§4.4  BAYESIAN INTERVAL-CENSORED REGRESSION  (Table 4.3)")

# warn if the stale npz is lying around
stale = RES / "bayesian_samples.npz"
if stale.exists():
    print("  NOTE: calibration/results/bayesian_samples.npz exists but is IGNORED")
    print("        — it is from an older run (4000 draws, wrong sign on key")
    print("        coefficients). Delete it to avoid confusion.")
    print()

reg_path   = CAL / "regression_results.csv"
trace_path = CAL / "regression_trace.nc"

beta_done = False
if reg_path.exists():
    reg = rd(reg_path)
    print("  [beta coefficients]  source: calibration/regression_results.csv")
    print(f"  {'Parameter':24s} {'Mean':>8s} {'SD':>7s} "
          f"{'2.5%':>9s} {'97.5%':>9s}  excl.0?")
    for _, r in reg.iterrows():
        lo = r.get("q025", np.nan); hi = r.get("q975", np.nan)
        mark = "<-- yes" if (lo > 0 or hi < 0) else ""
        print(f"  {str(r['parameter']):24s} {r['mean']:+8.3f} {r['std']:7.3f} "
              f"{lo:+9.3f} {hi:+9.3f}  {mark}")
    beta_done = True
else:
    skip("calibration/regression_results.csv not found")
    NEEDED.append((reg_path,
        "§4.4 Table 4.3 — the 12 beta coefficients (mean, SD, 95% CI)",
        "Run calibration/run_regression.py (it writes this file automatically)"))

# sigma + diagnostics need the chain-structured trace
print()
if trace_path.exists():
    try:
        import arviz as az
        idata = az.from_netcdf(trace_path)
        summ  = az.summary(idata, hdi_prob=0.95)
        # rename beta[i] rows to feature names where possible
        rename = {f"beta[{i}]": FEATURES[i] for i in range(len(FEATURES))}
        summ.index = [rename.get(ix, ix) for ix in summ.index]
        print("  [sigma + diagnostics]  source: calibration/regression_trace.nc")
        cols = [c for c in ["mean","sd","hdi_2.5%","hdi_97.5%",
                            "ess_bulk","r_hat"] if c in summ.columns]
        print(summ[cols].to_string())
        print()
        print("  ^ This block covers BOTH the sigma row of Table 4.3 AND the")
        print("    whole of Appendix D (n_eff = ess_bulk, r-hat = r_hat).")
    except ImportError:
        skip("arviz not installed  —  pip install arviz")
        NEEDED.append(("(arviz package)",
            "reading regression_trace.nc",
            "pip install arviz"))
else:
    skip("calibration/regression_trace.nc not found")
    if not beta_done:
        pass
    NEEDED.append((trace_path,
        "§4.4 sigma row (2.79) + ALL of Appendix D (r-hat, n_eff)",
        "run_regression.py does NOT save this by default. Add the 5-line "
        "patch (see chat) so it writes regression_trace.nc, then re-run it."))
    print("  Without this file the sigma estimate and the MCMC diagnostics")
    print("  (r-hat, n_eff) in Appendix D CANNOT be checked. See patch in chat.")

# ─────────────────────────────────────────────────────────────────────────────
# Appendix D  (covered above if the trace exists)
# ─────────────────────────────────────────────────────────────────────────────
sep("APPENDIX D  MCMC DIAGNOSTICS  (Table D.1)")
if trace_path.exists():
    print("  See the [sigma + diagnostics] block in §4.4 above — the ess_bulk")
    print("  column is n_eff and r_hat is r-hat. All should be ~1.00 / thousands.")
else:
    skip("regression_trace.nc not found — Appendix D cannot be verified")
    print("  Produce the trace with the run_regression.py patch (see chat).")

# ─────────────────────────────────────────────────────────────────────────────
# §3.5 / §3.6  surrogate models  (user has verified these manually)
# ─────────────────────────────────────────────────────────────────────────────
sep("§3.5 / §3.6  SURROGATE MODELS")
print("  Skipped — values (RMSE 0.853 / 0.291, R² 0.973, sigma 0.422, AUC 0.937)")
print("  were verified manually and confirmed correct.")

# ─────────────────────────────────────────────────────────────────────────────
# closing summary
# ─────────────────────────────────────────────────────────────────────────────
sep("OUTPUTS STILL NEEDED FOR A COMPLETE CHECK")
if not NEEDED:
    print("  None — every section had the file it needed.")
else:
    for i, (path, unlocks, how) in enumerate(NEEDED, 1):
        print(f"  {i}. {path}")
        print(f"     unlocks : {unlocks}")
        print(f"     produce : {how}")
        print()

print(SEP)
print("  END OF REPORT")
print(SEP + "\n")