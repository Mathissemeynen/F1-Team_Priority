"""
scripts/audit_params.py

Prints a full statistical audit of every estimated parameter across all
(race, compound) pairs in tyre_params.csv, plus pit_loss.csv and sc_prob.csv.

Run from project root:
    python scripts/audit_params.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__) + '/..')
import pandas as pd
import numpy as np
from config import DATA_DIR

PERCENTILES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def audit(df, label, columns):
    print(f"\n{'='*70}")
    print(f"  {label}  (n={len(df)} rows)")
    print(f"{'='*70}")
    for col in columns:
        if col not in df.columns:
            print(f"  {col}: ABSENT")
            continue
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if len(s) == 0:
            print(f"  {col}: all NaN")
            continue
        pcts = np.quantile(s, PERCENTILES)
        pct_str = "  ".join(f"p{int(p*100):3d}={v:8.3f}" for p, v in zip(PERCENTILES, pcts))
        print(f"\n  {col}")
        print(f"    n={len(s)}  mean={s.mean():.3f}  std={s.std():.3f}  "
              f"min={s.min():.3f}  max={s.max():.3f}")
        print(f"    {pct_str}")

# ── Tyre params ───────────────────────────────────────────────────────────────
tp_path = os.path.join(DATA_DIR, 'tyre_params.csv')
tp = pd.read_csv(tp_path)

print(f"\nTYRE PARAMS: {len(tp)} total rows")
print(f"  Compounds present: {sorted(tp['Compound'].unique())}")
print(f"  Seasons: {sorted(tp['Season'].unique())}")
print(f"  tyre_params_available=True: {tp['tyre_params_available'].sum()}")
print(f"  tyre_params_available=False: {(~tp['tyre_params_available']).sum()}")

# All params, all rows
audit(tp, "ALL TYRE PARAMS (all rows)",
      ['deg_pre', 'deg_post', 'cliff_lap', 'fuel_coeff', 'gap_coeff',
       'base_pace_sec', 'r_squared', 'n_obs'])

# Only available params
tp_avail = tp[tp['tyre_params_available'] == True]
audit(tp_avail, "TYRE PARAMS — available only",
      ['deg_pre', 'deg_post', 'cliff_lap', 'fuel_coeff', 'gap_coeff',
       'base_pace_sec', 'r_squared', 'n_obs'])

# Per compound
for compound in sorted(tp['Compound'].unique()):
    sub = tp_avail[tp_avail['Compound'] == compound]
    if len(sub) == 0: continue
    audit(sub, f"COMPOUND: {compound}  (n_avail={len(sub)})",
          ['deg_pre', 'deg_post', 'cliff_lap', 'base_pace_sec', 'r_squared', 'n_obs'])

# Sanity flags
print(f"\n{'='*70}")
print("  SANITY FLAGS")
print(f"{'='*70}")
flags = [
    ("deg_pre < 0",        tp_avail[tp_avail['deg_pre'] < 0]),
    ("deg_post < deg_pre", tp_avail[tp_avail['deg_post'] < tp_avail['deg_pre']]),
    ("cliff_lap < 5",      tp_avail[tp_avail['cliff_lap'] < 5]),
    ("cliff_lap > 50",     tp_avail[tp_avail['cliff_lap'] > 50]),
    ("base_pace < 60",     tp_avail[tp_avail['base_pace_sec'] < 60]),
    ("base_pace > 130",    tp_avail[tp_avail['base_pace_sec'] > 130]),
    ("r_squared < 0.1",    tp_avail[tp_avail['r_squared'] < 0.1]),
    ("n_obs < 5",          tp_avail[tp_avail['n_obs'] < 5]),
]
for label, flagged in flags:
    if len(flagged) > 0:
        print(f"\n  ⚠  {label}: {len(flagged)} rows")
        print(flagged[['Season','RaceName','Compound','deg_pre','deg_post',
                        'cliff_lap','base_pace_sec','r_squared','n_obs']].to_string(index=False))
    else:
        print(f"  ✓  {label}: 0 rows")

# ── Pit loss ──────────────────────────────────────────────────────────────────
pl_path = os.path.join(DATA_DIR, 'pit_loss.csv')
pl = pd.read_csv(pl_path).drop_duplicates(subset=['RaceName'])
audit(pl, "PIT LOSS (per circuit, deduplicated)",
      ['pit_loss_sec', 'pit_loss_sec_sc', 'n_stops', 'n_stops_sc'])

print("\n  Extreme pit loss values:")
extreme = pl[(pl['pit_loss_sec'] < 10) | (pl['pit_loss_sec'] > 35)]
if len(extreme) > 0:
    print(extreme[['RaceName','pit_loss_sec','n_stops']].to_string(index=False))
else:
    print("  None (all between 10-35s)")

# ── SC probability ────────────────────────────────────────────────────────────
sc_path = os.path.join(DATA_DIR, 'sc_prob.csv')
sc = pd.read_csv(sc_path).drop_duplicates(subset=['RaceName'])
audit(sc, "SC PROBABILITY (per circuit, deduplicated)",
      ['sc_prob', 'vsc_prob'])

print(f"\n  Circuits with sc_prob > 0.15: "
      f"{(sc['sc_prob'] > 0.15).sum()}")
print(f"  Circuits with sc_prob = 0:    "
      f"{(sc['sc_prob'] == 0).sum()}")

print("\n\nAudit complete.")
