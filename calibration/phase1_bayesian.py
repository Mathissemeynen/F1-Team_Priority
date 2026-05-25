"""
Phase 1 — Bayesian Interval-Censored Regression (fast, no compiler needed)
===========================================================================
Uses Numpyro + JAX instead of PyMC, which requires no g++ compiler.
Falls back to scipy MLE automatically if JAX is not installed.

Install:  pip install numpyro jax
Run:      python calibration/phase1_bayesian_fast.py

Reads:    calibration/results/features.csv   (from phase1_models.py)
          calibration/base_table.csv          (fallback if features.csv missing)
Outputs:  calibration/results/  (same filenames as before)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import norm

BASE = Path(__file__).resolve().parent
OUT  = BASE / "results"
OUT.mkdir(exist_ok=True)

# ── Try to import JAX / Numpyro ──────────────────────────────────────────
try:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    from numpyro.diagnostics import hpdi
    HAS_JAX = True
    print("✓ JAX + Numpyro detected — running full Bayesian MCMC")
    print(f"  JAX backend: {jax.default_backend()}")
except ImportError:
    HAS_JAX = False
    print("✗ JAX/Numpyro not found — falling back to scipy MLE")
    print("  Install with:  pip install numpyro jax")
    print("  MLE gives identical point estimates; uncertainty from Hessian.\n")


# ══════════════════════════════════════════════════════════════════════════
# LOAD DATA (reuse features.csv from phase1_models.py if available)
# ══════════════════════════════════════════════════════════════════════════

features_path = OUT / "features.csv"
if features_path.exists():
    df = pd.read_csv(features_path)
    print(f"Loaded features.csv: {len(df)} rows")
else:
    # Rebuild features from base_table
    print("features.csv not found — rebuilding from base_table.csv")
    raw = pd.read_csv(BASE / "base_table.csv")
    df = raw[raw["HasISTP"] == True].copy()
    # Minimal feature rebuild
    season_rounds = df.groupby("Season")["Round"].transform("max")
    df["season_progress"] = df["Round"] / season_rounds
    max_drv = df.groupby("Season")["D1Own_Pts"].transform("max").clip(lower=1)
    max_con = df.groupby("Season")["OwnTeam_Pts"].transform("max").clip(lower=1)
    df["drv_pts_gap_norm"]   = (df["D1Own_Pts"] - df["D1Opp_Pts"]) / max_drv
    df["con_pts_gap_norm"]   = (df["OwnTeam_Pts"] - df["RivalTeam_Pts"]) / max_con
    df["intra_drv_gap_norm"] = (df["D1Own_Pts"] - df["D2Own_Pts"]) / max_drv
    df["drv_pos_gap"]        = df["D1Opp_ChampPos"] - df["D1Own_ChampPos"]
    df["drv_battle_tight"]   = 1 / (1 + np.abs(df["D1Own_Pts"] - df["D1Opp_Pts"]) / max_drv)
    df["con_battle_tight"]   = 1 / (1 + np.abs(df["OwnTeam_Pts"] - df["RivalTeam_Pts"]) / max_con)
    df["late_con_tight"]     = df["season_progress"] * df["con_battle_tight"]
    df["d1own_on_hard"]      = (df.get("D1Own_Compound", "") == "HARD").astype(int)
    df["interval_width"]     = df["TP_high"] - df["TP_low"]
    df["team_idx"]           = pd.Categorical(df["Team"]).codes
    for t in ["BLOCK","EARLY_PIT","FASTEST_LAP","SC_STAY_OUT","STRATEGY_SPLIT"]:
        df[f"type_{t}"] = (df["Type"] == t).astype(int)
    print(f"  Rebuilt: {len(df)} rows")

# ── Feature set: top 12 by MI (from phase1_models.py output) ─────────────
# Using the compact set keeps the model well-identified and fast
FEATURES = [
    "RaceFraction", "laps_remaining_frac", "season_progress",
    "drv_pts_gap_norm", "intra_drv_gap_norm", "drv_battle_tight",
    "con_battle_tight", "late_con_tight",
    "d1own_on_hard",
    "type_FASTEST_LAP", "type_STRATEGY_SPLIT", "drv_pos_gap",
]
# Keep only features that actually exist in the dataframe
FEATURES = [f for f in FEATURES if f in df.columns]
print(f"Using {len(FEATURES)} features: {FEATURES}")

# Drop rows with NaN in any feature
mask = df[FEATURES].notna().all(axis=1)
df = df[mask].copy()
print(f"Rows after NaN drop: {len(df)}")

X_raw      = df[FEATURES].values.astype(float)
tp_low     = df["TP_low"].values.astype(float)
tp_high    = df["TP_high"].values.astype(float)
team_idx   = df["team_idx"].values.astype(int)
n_teams    = int(team_idx.max()) + 1
n_pred     = X_raw.shape[1]
team_names = pd.Categorical(df["Team"]).categories.tolist()

# Standardise
X_mu   = X_raw.mean(0);  X_sd = X_raw.std(0);  X_sd[X_sd == 0] = 1
X      = (X_raw - X_mu) / X_sd

print(f"\nData: n={len(df)}, features={n_pred}, teams={n_teams}")
w = df["interval_width"].values
print(f"  [0,1]={int((w==1).sum())}  "
      f"left-cens={int(((tp_low==0)&(tp_high<1)).sum())}  "
      f"right-cens={int(((tp_low>0)&(tp_high==1)).sum())}  "
      f"interval={int(((tp_low>0)&(tp_high<1)).sum())}")


# ══════════════════════════════════════════════════════════════════════════
# PATH A — NUMPYRO MCMC
# ══════════════════════════════════════════════════════════════════════════

if HAS_JAX:
    print("\n" + "="*70)
    print("BAYESIAN INTERVAL-CENSORED REGRESSION (Numpyro)")
    print("="*70)

    X_jax       = jnp.array(X)
    tp_low_jax  = jnp.array(tp_low)
    tp_high_jax = jnp.array(tp_high)
    team_idx_jax = jnp.array(team_idx)

    def interval_model(X, tp_low, tp_high, team_idx, n_teams):
        # Priors
        beta  = numpyro.sample("beta",  dist.Normal(0, 0.5).expand([n_pred]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.3))

        # Hierarchical team intercepts
        team_mu     = numpyro.sample("team_mu",    dist.Normal(0.5, 0.2))
        team_sigma  = numpyro.sample("team_sigma", dist.HalfNormal(0.15))
        team_offset = numpyro.sample("team_offset",dist.Normal(0, 1).expand([n_teams]))
        team_int    = numpyro.deterministic("team_intercept",
                          team_mu + team_sigma * team_offset)

        mu = team_int[team_idx] + X @ beta

        # Interval-censored likelihood
        Phi_hi = dist.Normal(0, 1).cdf((tp_high - mu) / sigma)
        Phi_lo = dist.Normal(0, 1).cdf((tp_low  - mu) / sigma)
        log_p  = jnp.log(Phi_hi - Phi_lo + 1e-12)
        numpyro.factor("obs", log_p.sum())

    kernel = NUTS(interval_model, target_accept_prob=0.9, max_tree_depth=10)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000,
                num_chains=4, chain_method="sequential", progress_bar=True)
    mcmc.run(
        jax.random.PRNGKey(42),
        X_jax, tp_low_jax, tp_high_jax, team_idx_jax, n_teams
    )
    mcmc.print_summary()
    samples = mcmc.get_samples()

    # ── Extract and back-transform beta ──────────────────────────────────
    beta_post = np.array(samples["beta"])          # (n_draws, n_pred)
    beta_orig = beta_post / X_sd                   # original scale

    orig_df = pd.DataFrame({
        "predictor": FEATURES,
        "mean":    beta_orig.mean(0),
        "sd":      beta_orig.std(0),
        "hdi_3%":  np.array([hpdi(beta_orig[:, i], 0.94)[0] for i in range(n_pred)]),
        "hdi_97%": np.array([hpdi(beta_orig[:, i], 0.94)[1] for i in range(n_pred)]),
    })
    orig_df["excludes_zero"] = ~((orig_df["hdi_3%"] < 0) & (orig_df["hdi_97%"] > 0))

    print("\n  Beta (original scale):")
    print(orig_df.round(4).to_string(index=False))
    orig_df.to_csv(OUT / "bayesian_beta_original.csv", index=False)

    # Team intercepts
    ti_post = np.array(samples["team_intercept"])  # (n_draws, n_teams)
    team_df = pd.DataFrame({
        "team":   team_names,
        "mean":   ti_post.mean(0),
        "sd":     ti_post.std(0),
        "hdi_3%":  np.array([hpdi(ti_post[:, i], 0.94)[0] for i in range(n_teams)]),
        "hdi_97%": np.array([hpdi(ti_post[:, i], 0.94)[1] for i in range(n_teams)]),
    })
    print("\n  Team intercepts:")
    print(team_df.round(4).to_string(index=False))
    team_df.to_csv(OUT / "bayesian_team_intercepts.csv", index=False)

    # Diagnostics
    try:
        from numpyro.diagnostics import summary as numpyro_summary
        extra = numpyro_summary(samples)
        print("\n  R-hat summary available in numpyro summary above.")
    except Exception:
        pass

    # Save samples
    np.savez(str(OUT / "bayesian_samples.npz"),
             beta=beta_post, beta_orig=beta_orig,
             team_intercept=ti_post,
             sigma=np.array(samples["sigma"]))
    print(f"\n  Samples saved to {OUT}/bayesian_samples.npz")

    # ── Posterior predictive coverage ────────────────────────────────────
    n_draws = min(500, beta_post.shape[0])
    sigma_dr = np.array(samples["sigma"])[:n_draws]
    coverage = np.zeros(len(df))
    for d in range(n_draws):
        mu_d = (ti_post[d, team_idx]
                + X @ beta_post[d])
        tp_star = np.random.normal(mu_d, sigma_dr[d])
        coverage += (tp_star >= tp_low) & (tp_star <= tp_high)
    coverage /= n_draws
    print(f"\n  Posterior predictive coverage: {coverage.mean():.3f}")
    for label, mask_ in [
        ("Full [0,1]",    w == 1.0),
        ("Narrow (<1.0)", w < 1.0),
        ("Narrow (<0.5)", w < 0.5),
    ]:
        if mask_.sum():
            print(f"    {label}: {coverage[mask_].mean():.3f}  (n={mask_.sum()})")

    USE_JAX_RESULTS = True

else:
    USE_JAX_RESULTS = False


# ══════════════════════════════════════════════════════════════════════════
# PATH B — SCIPY MLE FALLBACK
# ══════════════════════════════════════════════════════════════════════════

if not HAS_JAX:
    print("\n" + "="*70)
    print("INTERVAL-CENSORED REGRESSION — Maximum Likelihood (scipy)")
    print("="*70)
    print("  Point estimates + standard errors from observed Fisher information.")
    print("  Equivalent to Bayesian posterior means with flat priors.\n")

    n_params = n_pred + n_teams + 1   # beta + team_intercepts + log_sigma

    def neg_log_lik(params):
        beta_p   = params[:n_pred]
        t_int    = params[n_pred:n_pred + n_teams]
        log_sig  = params[n_pred + n_teams]
        sigma_p  = np.exp(log_sig)

        mu = t_int[team_idx] + X @ beta_p
        phi_hi = norm.cdf((tp_high - mu) / sigma_p)
        phi_lo = norm.cdf((tp_low  - mu) / sigma_p)
        ll = np.log(np.clip(phi_hi - phi_lo, 1e-12, None))
        return -ll.sum()

    # Initialise: beta=0, team intercepts=0.5, log_sigma=log(0.3)
    x0 = np.zeros(n_params)
    x0[n_pred:n_pred + n_teams] = 0.5
    x0[n_pred + n_teams] = np.log(0.3)

    print("  Optimising...", end=" ", flush=True)
    result = minimize(neg_log_lik, x0, method="L-BFGS-B",
                      options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6})
    print("done." if result.success else f"WARNING: {result.message}")

    beta_hat   = result.x[:n_pred]
    t_int_hat  = result.x[n_pred:n_pred + n_teams]
    sigma_hat  = np.exp(result.x[n_pred + n_teams])
    print(f"  sigma = {sigma_hat:.4f},  log-likelihood = {-result.fun:.2f}")

    # Standard errors from numerical Hessian
    try:
        from scipy.optimize import approx_fprime
        h = 1e-4
        hess = np.zeros((n_params, n_params))
        for i in range(n_params):
            def grad_i(p):
                return approx_fprime(p, neg_log_lik, h)[i]
            hess[i] = approx_fprime(result.x, grad_i, h)
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.diag(cov))
        se_beta = se[:n_pred] / X_sd
        se_ti   = se[n_pred:n_pred + n_teams]
        print("  Standard errors computed from Hessian.")
    except Exception as e:
        print(f"  Hessian failed ({e}), using bootstrap SEs (100 resamples)...")
        boot_betas = []
        for _ in range(100):
            idx_b = np.random.choice(len(df), len(df), replace=True)
            x0_b = result.x.copy()
            def nll_b(p, idx_=idx_b):
                b, ti, ls = p[:n_pred], p[n_pred:n_pred+n_teams], p[-1]
                s = np.exp(ls)
                m = ti[team_idx[idx_]] + X[idx_] @ b
                return -np.log(np.clip(
                    norm.cdf((tp_high[idx_]-m)/s) - norm.cdf((tp_low[idx_]-m)/s),
                    1e-12, None)).sum()
            r_b = minimize(nll_b, x0_b, method="L-BFGS-B",
                           options={"maxiter": 500})
            if r_b.success:
                boot_betas.append(r_b.x[:n_pred] / X_sd)
        boot_betas = np.array(boot_betas)
        se_beta = boot_betas.std(0)
        se_ti   = np.full(n_teams, np.nan)

    # Back-transform beta to original scale
    beta_orig_mle = beta_hat / X_sd
    z95 = 1.96
    orig_df = pd.DataFrame({
        "predictor":   FEATURES,
        "estimate":    beta_orig_mle,
        "se":          se_beta,
        "ci_lower_95": beta_orig_mle - z95 * se_beta,
        "ci_upper_95": beta_orig_mle + z95 * se_beta,
    })
    orig_df["significant_95"] = ~(
        (orig_df["ci_lower_95"] < 0) & (orig_df["ci_upper_95"] > 0)
    )
    print("\n  MLE estimates (original scale, 95% CI):")
    print(orig_df.round(4).to_string(index=False))
    orig_df.to_csv(OUT / "bayesian_beta_original.csv", index=False)

    # Team intercepts
    team_df = pd.DataFrame({
        "team":     team_names,
        "estimate": t_int_hat,
        "se":       se_ti,
    })
    print("\n  Team intercepts:")
    print(team_df.round(4).to_string(index=False))
    team_df.to_csv(OUT / "bayesian_team_intercepts.csv", index=False)

    USE_JAX_RESULTS = False


# ══════════════════════════════════════════════════════════════════════════
# SHARED: COEFFICIENT FOREST PLOT
# ══════════════════════════════════════════════════════════════════════════

print("\n  Generating coefficient plot...")

if USE_JAX_RESULTS:
    means   = orig_df["mean"].values
    lo      = orig_df["hdi_3%"].values
    hi      = orig_df["hdi_97%"].values
    ci_label = "94% HDI"
    sig     = orig_df["excludes_zero"].values
else:
    means   = orig_df["estimate"].values
    lo      = orig_df["ci_lower_95"].values
    hi      = orig_df["ci_upper_95"].values
    ci_label = "95% CI"
    sig     = orig_df["significant_95"].values

n = len(FEATURES)
colors = ["#1E64C8" if s else "#A0AEC0" for s in sig]

fig, ax = plt.subplots(figsize=(10, max(5, n * 0.45)))
for i, (m, l, h_, c) in enumerate(zip(means, lo, hi, colors)):
    ax.plot([l, h_], [i, i], color=c, linewidth=2, solid_capstyle="round")
    ax.plot(m, i, "o", color=c, markersize=6)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_yticks(range(n))
ax.set_yticklabels(FEATURES, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel(f"Coefficient — original scale  ({ci_label})", fontsize=10)
ax.set_title("Interval-Censored Regression Coefficients\n"
             "Blue = excludes zero, Grey = includes zero", fontsize=11)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "bayesian_coefficients.png", dpi=150)
plt.close(fig)
print(f"  Saved: {OUT}/bayesian_coefficients.png")

# Team intercept plot
fig2, ax2 = plt.subplots(figsize=(8, 4))
x_pos = range(len(team_names))
if USE_JAX_RESULTS:
    ax2.bar(x_pos, team_df["mean"], color="#1E64C8", alpha=0.7)
    ax2.errorbar(x_pos, team_df["mean"],
                 yerr=[team_df["mean"] - team_df["hdi_3%"],
                       team_df["hdi_97%"] - team_df["mean"]],
                 fmt="none", color="black", capsize=4)
else:
    ax2.bar(x_pos, team_df["estimate"], color="#1E64C8", alpha=0.7)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(team_names, rotation=20, ha="right", fontsize=9)
ax2.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="TP = 0.5")
ax2.set_ylabel("Baseline TP (team intercept)")
ax2.set_title("Team-Level Baseline Team Priority")
ax2.legend()
fig2.tight_layout()
fig2.savefig(OUT / "bayesian_team_intercepts.png", dpi=150)
plt.close(fig2)
print(f"  Saved: {OUT}/bayesian_team_intercepts.png")

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS: without ObservedReassigned
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("ROBUSTNESS: without ObservedReassigned rows")
print("="*70)

if "ObservedReassigned" in df.columns:
    df_r = df[df["ObservedReassigned"] == False].copy()
else:
    df_r = df.copy()
    print("  (ObservedReassigned column not found — skipping)")
    df_r = None

if df_r is not None and len(df_r) > 50:
    X_r    = (df_r[FEATURES].values.astype(float) - X_mu) / X_sd
    tpl_r  = df_r["TP_low"].values.astype(float)
    tph_r  = df_r["TP_high"].values.astype(float)
    ti_r   = df_r["team_idx"].values.astype(int)
    nt_r   = int(ti_r.max()) + 1
    print(f"  n={len(df_r)} (dropped {len(df)-len(df_r)} reassigned rows)")

    if HAS_JAX:
        X_jax_r  = jnp.array(X_r)
        tpl_jax_r = jnp.array(tpl_r)
        tph_jax_r = jnp.array(tph_r)
        ti_jax_r  = jnp.array(ti_r)

        mcmc_r = MCMC(NUTS(interval_model, target_accept_prob=0.9),
                      num_warmup=1000, num_samples=1000,
                      num_chains=4, chain_method="sequential", progress_bar=True)
        mcmc_r.run(jax.random.PRNGKey(43),
                   X_jax_r, tpl_jax_r, tph_jax_r, ti_jax_r, nt_r)
        samp_r = mcmc_r.get_samples()
        bp_r   = np.array(samp_r["beta"]) / X_sd

    else:
        def nll_r(params):
            b, ti, ls = params[:n_pred], params[n_pred:n_pred+nt_r], params[-1]
            s = np.exp(ls)
            m = ti[ti_r] + X_r @ b
            return -np.log(np.clip(
                norm.cdf((tph_r-m)/s) - norm.cdf((tpl_r-m)/s),
                1e-12, None)).sum()
        x0_r = np.zeros(n_pred + nt_r + 1)
        x0_r[n_pred:n_pred+nt_r] = 0.5
        x0_r[-1] = np.log(0.3)
        res_r = minimize(nll_r, x0_r, method="L-BFGS-B",
                         options={"maxiter": 2000})
        bp_r_mean = res_r.x[:n_pred] / X_sd
        bp_r = np.array([bp_r_mean])  # (1, n_pred) for consistent indexing

    comp = pd.DataFrame({
        "predictor":   FEATURES,
        "full_mean":   (beta_orig.mean(0) if HAS_JAX else beta_orig_mle),
        "robust_mean": bp_r.mean(0),
        "diff":        bp_r.mean(0) - (beta_orig.mean(0) if HAS_JAX else beta_orig_mle),
    })
    print("\n  Full vs Robust:")
    print(comp.round(4).to_string(index=False))
    comp.to_csv(OUT / "robustness_no_reassigned.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

if HAS_JAX:
    sig_coefs = orig_df[orig_df["excludes_zero"]]
    print(f"\n  Method: Bayesian MCMC (Numpyro)")
    print(f"  Coefficients with 94% HDI excluding zero: {len(sig_coefs)}")
else:
    sig_coefs = orig_df[orig_df["significant_95"]]
    print(f"\n  Method: Maximum Likelihood (scipy)")
    print(f"  Coefficients with 95% CI excluding zero: {len(sig_coefs)}")

if len(sig_coefs):
    print(sig_coefs[["predictor", orig_df.columns[1],
                      orig_df.columns[3], orig_df.columns[4]]].round(4).to_string(index=False))
else:
    print("  None — all intervals include zero.")

print(f"\n  Team intercepts ({['MLE','posterior mean'][HAS_JAX]}):")
for _, row in team_df.iterrows():
    val = row.get("mean", row.get("estimate", "?"))
    print(f"    {row['team']:30s}  TP = {val:.3f}")

print(f"\nOutputs saved to {OUT}/")
for f in sorted(OUT.glob("bayesian*")):
    print(f"  {f.name}")