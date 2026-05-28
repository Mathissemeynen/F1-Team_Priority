"""
calibration/run_regression.py

Interval-censored Bayesian regression of TP on championship-state features.
Fixed convergence issues vs the previous version:

  1. Logit-scale model: TP* is modelled on logit scale (unconstrained),
     then squashed to [0,1] via sigmoid. This removes the hard boundary
     that caused NUTS step sizes to collapse to ~1e-8.

  2. Non-centered parameterisation for team offsets: avoids the funnel
     geometry that caused the team-level parameters to not mix.

  3. Tighter beta priors: N(0, 0.5) instead of N(0, 1) — the logit
     scale already expands coefficients, so large priors are redundant.

  4. sigma prior: HalfNormal(0.3) instead of 0.5 — prevents sigma from
     wandering to large values that make the likelihood flat.

  5. More warmup: 1000 steps instead of 500.

Censoring convention on LOGIT scale:
  - Full [0,1]   : no constraint (any logit value is fine)
  - Left-cens    : logit(TP*) <= logit(TP_high)
  - Right-cens   : logit(TP*) >= logit(TP_low)
  - Two-sided    : logit(TP_low) <= logit(TP*) <= logit(TP_high)

Output: calibration/regression_results.csv  (posterior summary)
        calibration/regression_trace.nc      (full ArviZ trace, if arviz present)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy.special import logit, expit

CAL = os.path.dirname(os.path.abspath(__file__))

def rd(name):
    p = os.path.join(CAL, name)
    for enc in ('utf-8', 'cp1252', 'latin-1'):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'cannot read {name}')

# ── Load features ─────────────────────────────────────────────────────────────
df = rd('features.csv')
print(f'Loaded features.csv: {len(df)} rows')

FEATURES = [
    'RaceFraction', 'laps_remaining_frac', 'season_progress',
    'drv_pts_gap_norm', 'intra_drv_gap_norm',
    'drv_battle_tight', 'con_battle_tight', 'late_con_tight',
    'd1own_on_hard',
    'type_FASTEST_LAP', 'type_STRATEGY_SPLIT',
    'drv_pos_gap',
]
df = df.dropna(subset=FEATURES + ['TP_low', 'TP_high'])
print(f'After NaN drop: {len(df)} rows')

# Team encoding
teams     = sorted(df['Team'].unique())
team_idx  = np.array([teams.index(t) for t in df['Team']], dtype=np.int32)
n_teams   = len(teams)
print(f'Teams ({n_teams}): {teams}')

# Feature matrix (standardised)
X_raw = df[FEATURES].values.astype(float)
X_mean = X_raw.mean(axis=0)
X_std  = X_raw.std(axis=0).clip(min=1e-8)
X      = (X_raw - X_mean) / X_std
n, p   = X.shape

# Clip TP values to avoid logit(0) or logit(1)
EPS = 1e-4
tp_low  = df['TP_low'].clip(EPS, 1-EPS).values
tp_high = df['TP_high'].clip(EPS, 1-EPS).values

# Map to logit scale
logit_low  = logit(tp_low)
logit_high = logit(tp_high)

# Censoring type on LOGIT scale
eps = 1e-9
orig_low  = df['TP_low'].values
orig_high = df['TP_high'].values
is_full  = (orig_low <= eps) & (orig_high >= 1-eps)
is_left  = (orig_low <= eps) & (orig_high <  1-eps)
is_right = (orig_low >  eps) & (orig_high >= 1-eps)
is_two   = (orig_low >  eps) & (orig_high <  1-eps)

print(f'\nCensoring: full={is_full.sum()} left={is_left.sum()} '
      f'right={is_right.sum()} two={is_two.sum()}')

# ── Try JAX/NumPyro first, fall back to PyMC ─────────────────────────────────
def run_numpyro():
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    print('\n✓ JAX + NumPyro detected')

    def model(X, logit_low, logit_high,
               is_full, is_left, is_right, is_two,
               team_idx, n_teams, p):
        # Fixed effects — logit scale, tighter priors
        beta  = numpyro.sample('beta',
                    dist.Normal(jnp.zeros(p), 0.5 * jnp.ones(p)))
        sigma = numpyro.sample('sigma', dist.HalfNormal(0.3))

        # Team random effects — NON-CENTERED
        team_sigma  = numpyro.sample('team_sigma', dist.HalfNormal(0.5))
        team_offset = numpyro.sample('team_offset',
                          dist.Normal(jnp.zeros(n_teams), jnp.ones(n_teams)))
        team_mu     = numpyro.deterministic('team_mu',
                          team_sigma * team_offset)

        # Linear predictor on logit scale
        mu = jnp.dot(X, beta) + team_mu[team_idx]

        # Interval-censored likelihood using Normal CDF
        norm = dist.Normal(mu, sigma)
        log_p_full  = jnp.zeros_like(mu)
        log_p_left  = norm.log_cdf(logit_high)
        log_p_right = jnp.log1p(-jnp.exp(norm.log_cdf(logit_low)))
        log_p_two   = jnp.log(
            jnp.exp(norm.log_cdf(logit_high)) -
            jnp.exp(norm.log_cdf(logit_low)) + 1e-15)

        log_p = (jnp.where(is_full,  log_p_full,  0.0) +
                 jnp.where(is_left,  log_p_left,  0.0) +
                 jnp.where(is_right, log_p_right, 0.0) +
                 jnp.where(is_two,   log_p_two,   0.0))

        numpyro.factor('obs', log_p.sum())

    data = dict(
        X=jnp.array(X), logit_low=jnp.array(logit_low),
        logit_high=jnp.array(logit_high),
        is_full=jnp.array(is_full), is_left=jnp.array(is_left),
        is_right=jnp.array(is_right), is_two=jnp.array(is_two),
        team_idx=jnp.array(team_idx), n_teams=n_teams, p=p,
    )

    nuts   = NUTS(model, target_accept_prob=0.90,
                  max_tree_depth=12)
    mcmc   = MCMC(nuts, num_warmup=1500, num_samples=2000, num_chains=4,
                  progress_bar=True)
    mcmc.run(jax.random.PRNGKey(42), **data)
    mcmc.print_summary()
    return mcmc

def run_pymc():
    import pymc as pm

    print('\n✓ PyMC detected')

    with pm.Model() as model:
        beta       = pm.Normal('beta',      mu=0,  sigma=0.5, shape=p)
        sigma      = pm.HalfNormal('sigma', sigma=0.3)
        team_sigma = pm.HalfNormal('team_sigma', sigma=0.5)
        team_off   = pm.Normal('team_offset', mu=0, sigma=1, shape=n_teams)
        team_mu    = pm.Deterministic('team_mu', team_sigma * team_off)

        mu = pm.math.dot(X, beta) + team_mu[team_idx]

        import pytensor.tensor as pt
        from scipy.stats import norm as sp_norm

        Phi = lambda x: 0.5 * (1 + pt.erf(x / pt.sqrt(2.0)))

        ll_full  = pt.zeros_like(mu)
        ll_left  = pt.log(Phi((logit_high - mu) / sigma))
        ll_right = pt.log(1 - Phi((logit_low - mu) / sigma) + 1e-15)
        ll_two   = pt.log(
            Phi((logit_high - mu) / sigma) -
            Phi((logit_low  - mu) / sigma) + 1e-15)

        ll = (pt.where(is_full,  ll_full,  0.0) +
              pt.where(is_left,  ll_left,  0.0) +
              pt.where(is_right, ll_right, 0.0) +
              pt.where(is_two,   ll_two,   0.0))

        pm.Potential('obs', ll.sum())
        trace = pm.sample(2000, tune=1500, target_accept=0.90,
                          chains=4, return_inferencedata=True)
    import arviz as az
    az.summary(trace)
    return trace

# Try NumPyro first
try:
    import jax
    import numpyro
    mcmc = run_numpyro()

    # ── Save full chain-structured trace ──────────────────────────────────────
    # regression_trace.nc carries the posterior with chain structure intact,
    # which is what sigma, r-hat and n_eff (Table 4.3 sigma row + Appendix D)
    # are computed from. Without this file those numbers cannot be verified.
    try:
        import arviz as az
        idata = az.from_numpyro(mcmc)
        trace_path = os.path.join(CAL, 'regression_trace.nc')
        az.to_netcdf(idata, trace_path)
        print(f'Trace written: {trace_path}')
    except Exception as e:
        print(f'Could not save ArviZ trace ({e}); '
              f'install arviz (pip install arviz) to enable it.')

    samples = mcmc.get_samples()

    # ── Posterior summary ─────────────────────────────────────────────────────
    rows = []
    for name, feat in zip(FEATURES, range(p)):
        s = samples['beta'][:, feat]
        rows.append({
            'parameter': name,
            'mean': float(s.mean()), 'std': float(s.std()),
            'median': float(np.median(s)),
            'q05': float(np.percentile(s, 5)),
            'q95': float(np.percentile(s, 95)),
            'q025': float(np.percentile(s, 2.5)),
            'q975': float(np.percentile(s, 97.5)),
        })

    # Compute r_hat manually
    from numpyro.diagnostics import hpdi
    import numpyro.diagnostics as diag

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(CAL, 'regression_results.csv')
    out_df.to_csv(out_path, index=False)
    print(f'\nResults written: {out_path}')
    print(out_df[['parameter','mean','std','q025','q975']].to_string(index=False))

    # Team effects
    print('\nTeam effects (logit scale):')
    team_mu_s = samples['team_sigma'][:, None] * samples['team_offset']
    for i, t in enumerate(teams):
        s = team_mu_s[:, i]
        # Convert logit shift to approximate TP shift at midpoint
        tp_shift = expit(0.5 + float(s.mean())) - 0.5
        print(f'  {t:25s}  logit={s.mean():+.3f} ± {s.std():.3f}'
              f'  ≈TP shift {tp_shift:+.3f}')

except ImportError:
    try:
        run_pymc()
    except ImportError:
        print('\nNeither JAX/NumPyro nor PyMC found. '
              'Install with: pip install numpyro jax')