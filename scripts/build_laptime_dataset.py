"""
scripts/build_laptime_dataset.py

Reads from master_laps.csv (has all columns including championship context).
Joins pole times from master_circumstances.csv.
Target: GapToPole_sec = LapTime_sec - PoleTime_sec

Features:
  Tyre: TyreLife, TyreLifeSq, NormWear, CompoundRank, FreshTyre, StintNum
  Fuel: FuelLoad_kg (corrected kappa)
  Track status: ts_green, ts_sc, ts_vsc, ts_red
  Gap/position: GapCapped, IsLeader, GapBehind_capped, Position
  Car-behind pace: LapDelta_behind_1..5 (LapStart_s delta, lagged)
  Circuit: RaceName_enc, TotalLaps, PoleTime_sec (as circuit baseline)
  Driver/car: Driver_enc, Team_enc, Season,
              DriverPtsBefore, TeamPtsBefore,
              DriverChampPos, ConstructorPos (derived)
  Era: WheelEra
  Speed traps: SpeedI1-ST z-scored per race
  Rolling (gap-corrected): LastGapToPole, Roll3MeanGap, Roll5Std, StintBase
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

OUT_PATH   = os.path.join(DATA_DIR, 'laptime_model_dataset.csv')
HARDNESS   = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']
DRY        = set(HARDNESS)
MAX_STINT  = {1: 45, 2: 35, 3: 30}

# Load reference tables
circuit_df  = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
circ_map    = dict(zip(circuit_df['RaceName'], circuit_df['fuel_kpl']))
circum_df   = pd.read_csv(os.path.join(DATA_DIR, 'master_circumstances.csv'))
pole_map    = dict(zip(
    zip(circum_df['Season'].astype(int), circum_df['Round'].astype(int)),
    circum_df['PoleTime_sec']))

print("Loading master_laps.csv (this may take a moment)...")
master = pd.read_csv(os.path.join(DATA_DIR, 'master_laps.csv'),
                     low_memory=False)
# Exclude 2026: regulations too different, overtakes not comparable
master = master[master['Season'].astype(int) <= 2025].copy()
print(f"Loaded {len(master):,} rows, {master['Season'].nunique()} seasons (≤2025)")

def to_bool(s):
    return s.astype(str).str.lower().isin(['true','1','1.0'])

# Coerce types
num_cols = ['LapTime_sec','TyreLife','Position','GapToAhead_sec',
            'LapNumber','SpeedI1','SpeedI2','SpeedFL','SpeedST',
            'DriverPtsBefore','TeamPtsBefore','TotalLaps','LapsRemaining']
for c in num_cols:
    if c in master.columns:
        master[c] = pd.to_numeric(master[c], errors='coerce')

for c in ['PitInThisLap','PitOutThisLap','FreshTyre','Rainfall',
          'IsAccurate','Deleted','RedFlagLap']:
    if c in master.columns:
        master[c] = to_bool(master[c])
    else:
        master[c] = False

master['TrackStatus'] = pd.to_numeric(
    master['TrackStatus'], errors='coerce').fillna(1).astype(int)

# Skip wet races entirely
print("Removing wet races...")
wet_races = master[master['Rainfall']].groupby(
    ['Season','Round']).size().reset_index()[['Season','Round']]
wet_keys  = set(zip(wet_races['Season'], wet_races['Round']))
mask_dry  = ~master.apply(lambda r: (r['Season'], r['Round']) in wet_keys, axis=1)
master    = master[mask_dry].copy()
print(f"Remaining: {len(master):,} rows, "
      f"{master[['Season','Round']].drop_duplicates().shape[0]} races")

# Add pole time
master['Season_int'] = master['Season'].astype(int)
master['Round_int']  = master['Round'].astype(int)
master['PoleTime_sec'] = master.apply(
    lambda r: pole_map.get((r['Season_int'], r['Round_int']), np.nan), axis=1)

# Drop races without pole time
n_before = master[['Season','Round']].drop_duplicates().shape[0]
master = master[master['PoleTime_sec'].notna()].copy()
n_after = master[['Season','Round']].drop_duplicates().shape[0]
print(f"Races with pole time: {n_after}/{n_before}")

# Target
master['GapToPole_sec'] = master['LapTime_sec'] - master['PoleTime_sec']

# ── Feature engineering ───────────────────────────────────────────────────────
print("Engineering features...")

# Fuel load (corrected kappa)
def get_kappa(row):
    k = circ_map.get(row['RaceName'], 1.8)
    return float(np.clip(k, 1.0, 2.5))

master['kappa'] = master.apply(get_kappa, axis=1)
master['TotalLaps_f'] = master['TotalLaps'].fillna(
    master.groupby(['Season','Round'])['LapNumber'].transform('max'))
master['FuelLoad_kg'] = (
    master['kappa'] * master['TotalLaps_f'] -
    master['kappa'] * (master['LapNumber'] - 1)).clip(lower=0)

# Compound rank per race
def add_compound_rank(grp):
    dry_avail = [c for c in grp['Compound'].dropna().unique() if c in DRY]
    rmap = {c: i+1 for i,c in enumerate(
        sorted(dry_avail, key=lambda c: HARDNESS.index(c)
               if c in HARDNESS else 99))}
    grp['CompoundRank'] = grp['Compound'].map(rmap)
    return grp

master = master.groupby(['Season','Round'], group_keys=False)\
    .apply(add_compound_rank)

master['IsWet']      = master['Compound'].isin(['INTERMEDIATE','WET']).astype(int)
master['MaxStint']   = master['CompoundRank'].map(MAX_STINT).fillna(35)
master['NormWear']   = (master['TyreLife'] / master['MaxStint']).clip(0, 1)
master['TyreLifeSq'] = master['TyreLife'] ** 2

# Track status
master['ts_green'] = master['TrackStatus'].isin([1,2]).astype(int)
master['ts_sc']    = (master['TrackStatus'] == 4).astype(int)
master['ts_vsc']   = master['TrackStatus'].isin([5,6]).astype(int)
master['ts_red']   = (master['TrackStatus'] == 7).astype(int)

# Gap features — ahead
master['GapCapped']  = master['GapToAhead_sec'].replace(999,0).clip(0,5)
master['IsLeader']   = (master['GapToAhead_sec'] >= 999).astype(int)
# Drop InDirtyAir: replaced by GapBehind + LapDelta_behind features

# Gap behind: GapToAhead of the car directly behind us = gap from P+1 to us
# Compute by sorting by position within each (Season, Round, LapNumber)
# and shifting GapToAhead one position forward
master = master.sort_values(['Season','Round','LapNumber','Position'])
master['GapBehind_sec'] = (
    master.groupby(['Season','Round','LapNumber'])['GapToAhead_sec']
    .shift(-1)  # car behind us has their GapToAhead = our GapBehind
    .fillna(999)
    .clip(0, 999)
)
# Cap at 5s for model input (beyond 5s = no meaningful pressure)
master['GapBehind_capped'] = master['GapBehind_sec'].replace(999, 6.0).clip(0, 6.0)

# Race progression
master['LapFraction'] = master['LapNumber'] / master['TotalLaps_f']
master['WheelEra']    = (master['Season'] >= 2022).astype(int)
master['StintNum']    = pd.to_numeric(
    master.get('Stint', 1), errors='coerce').fillna(1).clip(1,4).astype(int)

# Championship positions (derived from points)
for col in ['DriverChampPos','ConstructorPos']:
    if col not in master.columns:
        # Derive: rank by points within (Season, Round)
        if col == 'DriverChampPos':
            master['DriverChampPos'] = master.groupby(
                ['Season','Round'])['DriverPtsBefore']\
                .rank(ascending=False, method='min')
        else:
            master['ConstructorPos'] = master.groupby(
                ['Season','Round'])['TeamPtsBefore']\
                .rank(ascending=False, method='min')

# Speed traps (z-score per race)
for sp in ['SpeedI1','SpeedI2','SpeedFL','SpeedST']:
    if sp in master.columns:
        mu = master.groupby(['Season','Round'])[sp].transform('mean')
        sd = master.groupby(['Season','Round'])[sp].transform('std')
        master[f'{sp}_z'] = ((master[sp] - mu) / sd.replace(0, 1)).fillna(0)

# Rolling features per driver — gap-corrected
print("Computing rolling features (slow)...")
master = master.sort_values(['Season','Round','Driver','LapNumber']).copy()

def add_rolling(grp):
    grp = grp.copy()
    gap = grp['GapToPole_sec']
    lt  = grp['LapTime_sec']
    grp['LastGapToPole'] = gap.shift(1)
    grp['Roll3MeanGap']  = gap.rolling(3, min_periods=1).mean().shift(1)
    grp['Roll5Std']      = lt.rolling(5, min_periods=2).std().shift(1).fillna(0)
    # Stint base pace: median gap-to-pole in laps 2-5 of stint
    def stint_base(sg):
        early = sg[
            (sg['TyreLife'].between(2,5)) &
            (sg['ts_green'].astype(bool)) &
            (~sg['PitInThisLap']) &
            sg['GapToPole_sec'].notna()
        ]['GapToPole_sec']
        base = float(early.median()) if len(early)>=2 \
               else float(sg['GapToPole_sec'].median())
        sg['StintBaseGap'] = base
        return sg
    grp = grp.groupby('StintNum', group_keys=False).apply(stint_base)
    return grp

master = master.groupby(['Season','Round','Driver'],
                         group_keys=False).apply(add_rolling)

# Derived features added after rolling computation
master['LastGapDeviation'] = master['LastGapToPole'] - master['StintBaseGap']
master = master.sort_values(['Season','Round','LapNumber','Position'])

# LapStart_s delta features — both directions, lagged 1-5 laps
# LapDelta_behind_N: LapStart_s(car behind) - LapStart_s(us)  [positive = behind is behind us]
# LapDelta_ahead_N:  LapStart_s(us) - LapStart_s(car ahead)   [positive = we are behind car ahead]
# These replace InDirtyAir with continuous, directional, lagged signals
if 'LapStart_s' in master.columns:
    master['LapStart_s'] = pd.to_numeric(master['LapStart_s'], errors='coerce')
    master = master.sort_values(['Season','Round','LapNumber','Position'])

    # Car directly behind (position + 1): shift by -1 within each lap group
    master['LapStart_behind'] = (
        master.groupby(['Season','Round','LapNumber'])['LapStart_s'].shift(-1))
    master['LapStartDelta_behind'] = master['LapStart_behind'] - master['LapStart_s']

    # Car directly ahead (position - 1): shift by +1 within each lap group
    master['LapStart_ahead'] = (
        master.groupby(['Season','Round','LapNumber'])['LapStart_s'].shift(1))
    master['LapStartDelta_ahead'] = master['LapStart_s'] - master['LapStart_ahead']

    # Lag 1-5 laps per driver for both directions
    master = master.sort_values(['Season','Round','Driver','LapNumber'])
    grp_drv = master.groupby(['Season','Round','Driver'])
    for lag in range(1, 6):
        master[f'LapDelta_behind_{lag}'] = (
            grp_drv['LapStartDelta_behind'].shift(lag).fillna(0.0))
        master[f'LapDelta_ahead_{lag}'] = (
            grp_drv['LapStartDelta_ahead'].shift(lag).fillna(0.0))
else:
    for lag in range(1, 6):
        master[f'LapDelta_behind_{lag}'] = 0.0
        master[f'LapDelta_ahead_{lag}']  = 0.0

master = master.sort_values(['Season','Round','Driver','LapNumber'])
grp_drv = master.groupby(['Season','Round','Driver'])
master['LastSpeedST_z'] = grp_drv['SpeedST_z'].shift(1)     if 'SpeedST_z' in master.columns else np.nan
master['LastSpeedI2_z'] = grp_drv['SpeedI2_z'].shift(1)     if 'SpeedI2_z' in master.columns else np.nan

master['RaceID'] = (master['Season'].astype(str) + '_' +
                    master['Round'].astype(int).astype(str).str.zfill(2))

# ── Train/Val/Test split ──────────────────────────────────────────────────────
rng = np.random.default_rng(42)
races = master[['Season','Round','RaceID']].drop_duplicates().reset_index(drop=True)
races['Split'] = 'train'
for s in races['Season'].unique():
    idx = races[races['Season']==s].index.tolist()
    rng.shuffle(idx)
    n=len(idx); nv=max(1,round(n*0.15)); nt=max(1,round(n*0.15))
    races.loc[idx[:nv],'Split']      = 'val'
    races.loc[idx[nv:nv+nt],'Split'] = 'test'
master = master.merge(races[['RaceID','Split']], on='RaceID', how='left')

# ── Select output columns ─────────────────────────────────────────────────────
out_cols = [
    'RaceID','Season','Round','RaceName','Driver','Team','Split',
    'LapNumber','LapFraction','LapsRemaining','TotalLaps_f',
    'LapTime_sec','GapToPole_sec','PoleTime_sec',
    # Tyre
    'TyreLife','TyreLifeSq','NormWear','CompoundRank','IsWet',
    'FreshTyre','StintNum',
    # Fuel
    'FuelLoad_kg',
    # Track status
    'ts_green','ts_sc','ts_vsc','ts_red',
    # Gap/position
    'GapCapped','IsLeader','GapBehind_capped','Position',
    # Car-behind pace signals (LapStart_s delta, lagged 1-5 laps)
    'LapDelta_behind_1','LapDelta_behind_2','LapDelta_behind_3',
    'LapDelta_behind_4','LapDelta_behind_5',
    # Car-ahead pace signals (LapStart_s delta, lagged 1-5 laps)
    'LapDelta_ahead_1','LapDelta_ahead_2','LapDelta_ahead_3',
    'LapDelta_ahead_4','LapDelta_ahead_5',
    # Driver/team/championship
    'DriverPtsBefore','TeamPtsBefore',
    'DriverChampPos','ConstructorPos','WheelEra',
    # Speed traps
    'SpeedI1_z','SpeedI2_z','SpeedFL_z','SpeedST_z',
    # Rolling (gap-corrected)
    'LastGapToPole','LastGapDeviation','Roll5Std','StintBaseGap',
    'LastSpeedST_z','LastSpeedI2_z',
    # Pit flags & quality
    'PitInThisLap','PitOutThisLap','IsAccurate','Deleted',
]
out_cols = [c for c in out_cols if c in master.columns]
dataset  = master[out_cols].copy()

print(f"\nTotal rows: {len(dataset):,}")
print(f"Races: {dataset['RaceID'].nunique()}")
print(f"\nSplit:")
print(dataset.groupby('Split').size().to_string())
print(f"\nTarget stats:")
print(dataset['GapToPole_sec'].describe().round(3).to_string())
print(f"\nNull rates in key features:")
for c in ['GapToPole_sec','LastGapToPole','Roll3MeanGap',
          'DriverChampPos','ConstructorPos','CompoundRank']:
    if c in dataset.columns:
        print(f"  {c:20s}: {100*dataset[c].isna().mean():.1f}%")

dataset.to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")