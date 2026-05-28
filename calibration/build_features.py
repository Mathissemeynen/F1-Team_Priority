"""
calibration/build_features.py

Builds calibration/features.csv from the current base_table.csv.
One row per decision point with HasISTP=True.
Produces the exact feature set expected by the regression scripts.

Features:
  RaceFraction        - DecisionLap / TotalLaps
  laps_remaining_frac - LapsRemaining / TotalLaps
  season_progress     - Round / max(Round) within season
  drv_pts_gap_norm    - (D1Own_Pts - D1Opp_Pts) / (max_pts_in_season + 1)
  intra_drv_gap_norm  - (D1Own_Pts - D2Own_Pts) / (max_pts_in_season + 1)
  drv_battle_tight    - 1 if |D1Own_Pts - D1Opp_Pts| <= 25 else 0
  con_battle_tight    - 1 if |OwnTeam_Pts - RivalTeam_Pts| <= 40 else 0
  late_con_tight      - drv_battle_tight * (RaceFraction > 0.7)
  d1own_on_hard       - 1 if D1Own_Compound == HARD
  type_FASTEST_LAP    - dummy
  type_STRATEGY_SPLIT - dummy
  drv_pos_gap         - D1Opp_ChampPos - D1Own_ChampPos (positive = own ahead)

Target:
  TP_low, TP_high     - ISTP interval bounds
  Team                - for team fixed effects
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np

CAL = os.path.dirname(os.path.abspath(__file__))

def rd(name):
    p = os.path.join(CAL, name)
    for enc in ('utf-8', 'cp1252', 'latin-1'):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'cannot read {name}')

base = rd('base_table.csv')
print(f'Loaded base_table.csv: {len(base)} rows')

# Keep only rows with an ISTP
df = base[base['HasISTP']].copy()
print(f'HasISTP=True: {len(df)} rows')

# ── Season-level normalisation denominator ────────────────────────────────────
# Max possible points at the end of each season ≈ 25 * n_races
season_rounds = base.groupby('Season')['Round'].max().rename('max_round')
df = df.join(season_rounds, on='Season')
# Simple approximation: 25 * max_round
df['max_pts_season'] = 25.0 * df['max_round']

# ── Feature engineering ───────────────────────────────────────────────────────
df['RaceFraction']      = pd.to_numeric(df['RaceFraction'],        errors='coerce')
df['LapsRemaining']     = pd.to_numeric(df['LapsRemaining'],       errors='coerce')
df['TotalLaps']         = pd.to_numeric(df['TotalLaps'],           errors='coerce')
df['D1Own_Pts']         = pd.to_numeric(df['D1Own_Pts'],           errors='coerce')
df['D1Opp_Pts']         = pd.to_numeric(df['D1Opp_Pts'],           errors='coerce')
df['D2Own_Pts']         = pd.to_numeric(df['D2Own_Pts'],           errors='coerce')
df['OwnTeam_Pts']       = pd.to_numeric(df['OwnTeam_Pts'],         errors='coerce')
df['RivalTeam_Pts']     = pd.to_numeric(df['RivalTeam_Pts'],       errors='coerce')
df['D1Own_ChampPos']    = pd.to_numeric(df['D1Own_ChampPos'],      errors='coerce')
df['D1Opp_ChampPos']    = pd.to_numeric(df['D1Opp_ChampPos'],      errors='coerce')

df['laps_remaining_frac'] = df['LapsRemaining'] / df['TotalLaps'].clip(lower=1)
df['season_progress']     = df['Round'] / df['max_round'].clip(lower=1)

denom = df['max_pts_season'].clip(lower=1)
df['drv_pts_gap_norm']  = (df['D1Own_Pts'] - df['D1Opp_Pts']) / denom
df['intra_drv_gap_norm']= (df['D1Own_Pts'] - df['D2Own_Pts']) / denom

df['drv_battle_tight']  = (
    (df['D1Own_Pts'] - df['D1Opp_Pts']).abs() <= 25).astype(float)
df['con_battle_tight']  = (
    (df['OwnTeam_Pts'] - df['RivalTeam_Pts']).abs() <= 40).astype(float)
df['late_con_tight']    = (
    df['con_battle_tight'] * (df['RaceFraction'] > 0.7)).astype(float)

df['d1own_on_hard']     = (
    df['D1Own_Compound'].astype(str).str.upper() == 'HARD').astype(float)

df['type_FASTEST_LAP']   = (df['Type'] == 'FASTEST_LAP').astype(float)
df['type_STRATEGY_SPLIT']= (df['Type'] == 'STRATEGY_SPLIT').astype(float)

df['drv_pos_gap']       = df['D1Opp_ChampPos'] - df['D1Own_ChampPos']

# ── Output columns ────────────────────────────────────────────────────────────
FEATURES = [
    'RaceFraction', 'laps_remaining_frac', 'season_progress',
    'drv_pts_gap_norm', 'intra_drv_gap_norm',
    'drv_battle_tight', 'con_battle_tight', 'late_con_tight',
    'd1own_on_hard',
    'type_FASTEST_LAP', 'type_STRATEGY_SPLIT',
    'drv_pos_gap',
]
TARGETS = ['TP_low', 'TP_high']
META    = ['Season', 'Round', 'RaceName', 'DecisionLap', 'Type', 'Team',
           'LeadDriverOwn', 'SecondDriver', 'LeadDriverOpp',
           'ObservedAction', 'ObservedBranch']

out_cols = META + FEATURES + TARGETS
out = df[out_cols].copy()

# Drop rows where any feature is NaN
before = len(out)
out = out.dropna(subset=FEATURES + TARGETS)
after  = len(out)
if before - after:
    print(f'Dropped {before-after} rows with NaN features/targets')

out_path = os.path.join(CAL, 'features.csv')
out.to_csv(out_path, index=False, encoding='utf-8')
print(f'Written: {out_path}')
print(f'  Rows    : {len(out)}')
print(f'  Features: {len(FEATURES)}  ({", ".join(FEATURES)})')
print(f'  Targets : TP_low, TP_high')

# Quick summary of censoring structure
eps = 1e-9
full   = ((out['TP_low'] <= eps) & (out['TP_high'] >= 1-eps)).sum()
left   = ((out['TP_low'] <= eps) & (out['TP_high'] <  1-eps)).sum()
right  = ((out['TP_low'] >  eps) & (out['TP_high'] >= 1-eps)).sum()
two    = ((out['TP_low'] >  eps) & (out['TP_high'] <  1-eps)).sum()
print(f'\nCensoring:')
print(f'  Full [0,1]         : {full} ({100*full/len(out):.1f}%)')
print(f'  Left-censored      : {left} ({100*left/len(out):.1f}%)')
print(f'  Right-censored     : {right} ({100*right/len(out):.1f}%)')
print(f'  Genuine two-sided  : {two} ({100*two/len(out):.1f}%)')
