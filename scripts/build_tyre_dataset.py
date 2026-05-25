"""
scripts/build_tyre_dataset.py

Builds the tyre degradation modelling dataset from raw lap files.

Target variable:
    ResidualLapTime = LapTime_sec - StintMedianLapTime
    (removes driver pace, car pace, circuit pace, fuel trend within stint)

Features:
    TyreAge           - continuous, primary predictor
    CompoundRank      - ordinal 1 (hardest) to 5 (softest) within this race
    TrackLayout       - categorical (canonical circuit name)
    WheelEra          - 0 = pre-2022 (13-inch), 1 = post-2022 (18-inch)
    StintNumber       - which stint this is (1, 2, 3+)
    FuelLoad_kg       - fuel load (kg) at start of this lap
    GapForReg         - gap to car ahead (seconds), capped at 5s (leader=0)
    TeamStrengthRatio - team pts / leader pts at race start (0-1)
    ConstructorPos    - championship position at race start (1-10)

Split strategy: hold out entire races (not rows).
    Train: 70% of races, Val: 15%, Test: 15%, stratified by season.
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

# ── Compound hardness ordering ────────────────────────────────────────────────
# Lower = harder, higher = softer.
# 2018-2019 used named compounds; 2019+ moved to C1-C5.
# We map to a unified hardness scale: 1=hardest, 5=softest.
HARDNESS = {
    'HARD':       1,
    'MEDIUM':     2,
    'SOFT':       3,
    'SUPERSOFT':  4,
    'ULTRASOFT':  5,
    'HYPERSOFT':  6,   # only Monaco 2018
    'INTERMEDIATE': 7, # wet — handled separately
    'WET':        8,
}

def compound_rank_in_race(compounds_used):
    """
    Given the set of dry compounds used in a race, rank them 1 (hardest)
    to N (softest) where N = number of dry compounds used.
    Returns dict: compound_name -> rank_in_race (1=hardest)
    """
    dry = [c for c in compounds_used
           if c in HARDNESS and c not in ('INTERMEDIATE', 'WET')]
    if not dry:
        return {}
    sorted_dry = sorted(set(dry), key=lambda c: HARDNESS.get(c, 99))
    return {c: rank + 1 for rank, c in enumerate(sorted_dry)}

def clean_bool(s, df_index):
    try:
        return s.fillna(False).astype(bool)
    except Exception:
        return pd.Series(False, index=df_index)

# ── Load standings for team strength features ─────────────────────────────────
standings = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))

# Team pts before race: take max per team per (season, round) for the leader
team_pts = (standings.groupby(['Season', 'Round', 'Team'])['TeamPtsBefore']
            .first().reset_index())
season_leader_pts = (team_pts.groupby(['Season', 'Round'])['TeamPtsBefore']
                     .max().reset_index()
                     .rename(columns={'TeamPtsBefore': 'LeaderPtsBefore'}))

# Constructor championship position: rank teams by TeamPtsBefore within (season, round)
team_pts['ConstructorPos'] = (team_pts.groupby(['Season', 'Round'])['TeamPtsBefore']
                               .rank(ascending=False, method='min').astype(int))

lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
print(f"Processing {len(lap_files)} lap files...")

all_rows = []

for f in lap_files:
    laps = pd.read_csv(f, low_memory=False)
    if len(laps) == 0:
        continue

    season   = int(laps['Season'].iloc[0])
    rnd      = int(laps['Round'].iloc[0])
    racename = laps['RaceName'].iloc[0]

    # Circuit fuel params
    cp = circuit_params[circuit_params['RaceName'] == racename]
    kappa = float(cp['fuel_kpl'].values[0]) if len(cp) > 0 else 1.7
    total_laps = int(laps['LapNumber'].max())
    starting_fuel = kappa * total_laps + 1.20 * 0.72
    laps['FuelLoad_kg'] = (starting_fuel - kappa * (laps['LapNumber'] - 1)).clip(lower=0.0)

    # Boolean columns
    for col in ['PitInThisLap', 'PitOutThisLap', 'RedFlagLap', 'Deleted']:
        laps[col] = clean_bool(laps.get(col, pd.Series(False, index=laps.index)), laps.index)

    laps['IsAccurate'] = laps.get('IsAccurate', pd.Series(True, index=laps.index)).fillna(True)

    # Numeric coercion
    laps['LapTime_sec'] = pd.to_numeric(laps.get('LapTime_sec'), errors='coerce')
    laps['TyreLife']    = pd.to_numeric(laps.get('TyreLife'),    errors='coerce')
    laps['GapToAhead_sec'] = pd.to_numeric(
        laps.get('GapToAhead_sec', 999.0), errors='coerce').fillna(999.0)

    # TrackStatus normalisation
    laps['TrackStatus'] = (laps['TrackStatus'].astype(str).str.strip()
                           .str.replace(r'\.0$', '', regex=True).str[0]
                           .replace({'n': '1', 'N': '1'}))

    race_median = laps['LapTime_sec'].median()
    if pd.isna(race_median):
        continue

    # Clean lap filter
    # Skip races with any rainfall — wet laps invalidate the residual model
    if 'Rainfall' in laps.columns and laps['Rainfall'].any():
        continue

    clean_mask = (
        (~laps['PitInThisLap']) &
        (~laps['PitOutThisLap']) &
        (~laps['Deleted']) &
        (laps['IsAccurate'].astype(bool)) &
        (laps['TrackStatus'].isin(['1', '2'])) &
        (laps['LapTime_sec'].notna()) &
        (laps['TyreLife'].notna()) &
        (laps['Compound'].notna()) &
        (laps['LapTime_sec'].astype(str).str.strip() != '') &
        (laps['LapTime_sec'] < race_median * 1.15) &
        (laps['LapTime_sec'] > race_median * 0.85) &
        (~laps.get('RedFlagLap', pd.Series(False, index=laps.index))) &
        # Exclude wet/intermediate compound laps
        (~laps['Compound'].isin(['INTERMEDIATE', 'WET']))
    )
    clean = laps[clean_mask].copy()
    if len(clean) < 10:
        continue

    # Compound rank within this race
    dry_compounds = [c for c in clean['Compound'].unique()
                     if c not in ('INTERMEDIATE', 'WET', '', 'nan')
                     and pd.notna(c)]
    rank_map = compound_rank_in_race(dry_compounds)
    clean['CompoundRank'] = clean['Compound'].map(rank_map)
    # Drop rows with unknown compound rank or wet tyres
    clean = clean[clean['CompoundRank'].notna()].copy()
    if len(clean) < 10:
        continue

    # Stint number (use FastF1 Stint column if available)
    if 'Stint' in clean.columns:
        clean['StintNumber'] = pd.to_numeric(clean['Stint'], errors='coerce').fillna(1).astype(int)
    else:
        # Reconstruct from PitIn events
        clean['StintNumber'] = 1
        for drv, grp in clean.groupby('Driver'):
            stint_num = 1
            for idx in grp.sort_values('LapNumber').index:
                clean.at[idx, 'StintNumber'] = stint_num

    # Cap stint number at 3+
    clean['StintNumber'] = clean['StintNumber'].clip(upper=3)

    # Gap regressor: leader gets 0, capped at 5s (beyond 5s = free air for deg purposes)
    clean['GapForReg'] = clean['GapToAhead_sec'].replace(999.0, 0.0).clip(upper=5.0)

    # Stint median lap time — computed per (driver, stint)
    # Only use laps from laps 3+ of the stint to avoid warm-up/out-lap artefacts
    def compute_stint_median(grp):
        tyre_age = grp['TyreLife']
        mature = grp[tyre_age >= 3]
        if len(mature) >= 3:
            return mature['LapTime_sec'].median()
        return grp['LapTime_sec'].median()

    # Identify stints by (driver, StintNumber)
    stint_medians = (clean.groupby(['Driver', 'StintNumber'])
                     .apply(compute_stint_median)
                     .reset_index()
                     .rename(columns={0: 'StintMedianLapTime'}))
    clean = clean.merge(stint_medians, on=['Driver', 'StintNumber'], how='left')
    clean['ResidualLapTime'] = clean['LapTime_sec'] - clean['StintMedianLapTime']

    # Drop rows with missing residual
    clean = clean[clean['ResidualLapTime'].notna()].copy()

    # Wheel era
    clean['WheelEra'] = 1 if season >= 2022 else 0

    # Track layout (canonical race name)
    clean['TrackLayout'] = racename

    # Team strength features
    ldr = season_leader_pts[(season_leader_pts['Season'] == season) &
                            (season_leader_pts['Round'] == rnd)]
    leader_pts = float(ldr['LeaderPtsBefore'].values[0]) if len(ldr) > 0 else 1.0
    leader_pts = max(leader_pts, 1.0)  # avoid division by zero at race 1

    tp_merge = team_pts[(team_pts['Season'] == season) & (team_pts['Round'] == rnd)]
    clean = clean.merge(tp_merge[['Team', 'TeamPtsBefore', 'ConstructorPos']],
                        on='Team', how='left')
    clean['TeamPtsBefore'] = clean['TeamPtsBefore'].fillna(0.0)
    clean['TeamStrengthRatio'] = (clean['TeamPtsBefore'] / leader_pts).clip(0.0, 1.0)
    clean['ConstructorPos'] = clean['ConstructorPos'].fillna(10).astype(int)

    # Select output columns
    out_cols = [
        'Season', 'Round', 'RaceName', 'TrackLayout',
        'Driver', 'Team',
        'LapNumber', 'TyreLife', 'CompoundRank', 'Compound',
        'StintNumber', 'WheelEra',
        'LapTime_sec', 'StintMedianLapTime', 'ResidualLapTime',
        'FuelLoad_kg', 'GapForReg',
        'TeamStrengthRatio', 'ConstructorPos',
    ]
    out_cols = [c for c in out_cols if c in clean.columns]
    all_rows.append(clean[out_cols])

print(f"Assembled {sum(len(r) for r in all_rows)} clean laps across "
      f"{len(all_rows)} races.")

dataset = pd.concat(all_rows, ignore_index=True)

# ── Train/Val/Test split by race ───────────────────────────────────────────────
# Stratify by season: hold out 15% of races per season for val, 15% for test.
rng = np.random.default_rng(42)
race_ids = dataset[['Season', 'Round', 'RaceName']].drop_duplicates().reset_index(drop=True)
race_ids['Split'] = 'train'

for season in race_ids['Season'].unique():
    mask = race_ids['Season'] == season
    idx = race_ids[mask].index.tolist()
    rng.shuffle(idx)
    n = len(idx)
    n_val  = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))
    race_ids.loc[idx[:n_val],          'Split'] = 'val'
    race_ids.loc[idx[n_val:n_val+n_test], 'Split'] = 'test'

dataset = dataset.merge(race_ids[['Season', 'Round', 'Split']],
                        on=['Season', 'Round'], how='left')

split_counts = dataset.groupby('Split').size()
print("\nDataset split (rows):")
print(split_counts.to_string())
print(f"\nTotal rows: {len(dataset)}")
print(f"Unique tracks: {dataset['TrackLayout'].nunique()}")
print(f"Compound ranks: {sorted(dataset['CompoundRank'].unique())}")
print(f"Seasons: {sorted(dataset['Season'].unique())}")

out_path = os.path.join(DATA_DIR, 'tyre_model_dataset.csv')
dataset.to_csv(out_path, index=False)
print(f"\nSaved {out_path}")
