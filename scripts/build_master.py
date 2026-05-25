"""
scripts/build_master.py

Assembles master_laps.csv from all individual lap CSVs and parameter tables.
Processes one race file at a time to avoid out-of-memory errors.
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

standings      = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
tyre_params    = pd.read_csv(os.path.join(DATA_DIR, 'tyre_params.csv'))
pit_loss       = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
sc_prob        = pd.read_csv(os.path.join(DATA_DIR, 'sc_prob.csv'))
pairs          = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))

# Tyre merge table
tyre_cols = ['RaceName', 'Compound', 'base_pace_sec', 'deg_pre', 'deg_post',
             'cliff_lap', 'fuel_coeff', 'r_squared', 'tyre_params_available']
for extra in ['gap_coeff']:
    if extra in tyre_params.columns:
        tyre_cols.append(extra)
tyre_cols  = [c for c in tyre_cols if c in tyre_params.columns]
tyre_merge = (tyre_params[tyre_params['tyre_params_available'] == True]
              [tyre_cols].copy())

sc_cols   = [c for c in ['RaceName', 'sc_prob', 'vsc_prob']
             if c in sc_prob.columns]
sc_merge  = sc_prob[sc_cols].copy()

pair_cols = [c for c in ['Season', 'Round', 'TeamA', 'TeamB',
                          'LeadDriverA', 'SecondDriverA',
                          'LeadDriverB', 'SecondDriverB']
             if c in pairs.columns]
pair_merge = pairs[pair_cols].copy()

season_max = (pairs.groupby('Season')['Round']
              .max().rename('SeasonMaxRound').reset_index())

# Build a fast lookup: (season, round) -> (set of TeamA names, set of TeamB names)
# This handles minor string differences by comparing after stripping/lowering
pair_lookup = {}
for _, row in pairs.iterrows():
    key = (int(row['Season']), int(row['Round']))
    pair_lookup[key] = (
        str(row['TeamA']).strip().lower(),
        str(row['TeamB']).strip().lower()
    )

lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
if not lap_files:
    print("No laps_*.csv files found.")
    sys.exit(1)

out_path       = os.path.join(DATA_DIR, 'master_laps.csv')
header_written = False
total_rows     = 0

for i, f in enumerate(lap_files):
    laps = pd.read_csv(f, low_memory=False)
    if len(laps) == 0:
        continue

    season = int(laps['Season'].iloc[0])
    rnd    = int(laps['Round'].iloc[0])

    # Merge standings
    laps = laps.merge(
        standings[['Season', 'Round', 'Driver', 'Team',
                   'DriverPtsBefore', 'TeamPtsBefore']],
        on=['Season', 'Round', 'Driver', 'Team'], how='left'
    )

    # Merge tyre params
    laps = laps.merge(tyre_merge, on=['RaceName', 'Compound'], how='left')
    laps['tyre_params_available'] = (
        laps['tyre_params_available']
        .fillna(False)
        .infer_objects(copy=False)
        .astype(bool)
    )

    # Merge pit loss, SC prob, circuit params
    laps = laps.merge(pit_loss[["RaceName","pit_loss_sec","pit_loss_sec_sc"]],
                      on='RaceName', how='left')
    laps = laps.merge(sc_merge, on='RaceName', how='left')
    laps = laps.merge(circuit_params[['RaceName', 'fuel_kpl']],
                      on='RaceName', how='left')
    laps = laps.merge(pair_merge, on=['Season', 'Round'], how='left')

    # Derived columns
    total_laps_race   = laps['LapNumber'].max()
    laps['TotalLaps']     = total_laps_race
    laps['LapsRemaining'] = total_laps_race - laps['LapNumber']
    laps['StartingFuel_kg'] = laps['fuel_kpl'] * total_laps_race + 1.20 * 0.72
    laps['FuelLoad_kg'] = (
        laps['StartingFuel_kg'] - laps['fuel_kpl'] * (laps['LapNumber'] - 1)
    ).clip(lower=0.0)

    smr = season_max[season_max['Season'] == season]['SeasonMaxRound']
    season_max_round = int(smr.values[0]) if len(smr) > 0 else rnd
    laps['RacesRemaining'] = season_max_round - rnd

    # IsTargetTeam — compare lowercased strings to handle minor naming differences
    key = (season, rnd)
    if key in pair_lookup:
        team_a_lower, team_b_lower = pair_lookup[key]
        team_lower = laps['Team'].astype(str).str.strip().str.lower()
        laps['IsTargetTeam'] = (
            (team_lower == team_a_lower) | (team_lower == team_b_lower)
        )
    else:
        laps['IsTargetTeam'] = False

    # Driver role flags
    for col, driver_col in [
        ('IsLeadDriverA',   'LeadDriverA'),
        ('IsSecondDriverA', 'SecondDriverA'),
        ('IsLeadDriverB',   'LeadDriverB'),
        ('IsSecondDriverB', 'SecondDriverB'),
    ]:
        laps[col] = (laps['Driver'] == laps[driver_col]) if driver_col in laps.columns else False

    # Normalise TrackStatus to clean single-character strings.
    # FastF1 sometimes returns multi-character codes like '21' (yellow+SC).
    # We keep only the first character which gives the primary status.
    laps['TrackStatus'] = (
        laps['TrackStatus']
        .astype(str)
        .str.strip()
        .str.replace(r'\.0$', '', regex=True)   # remove float suffix
        .str[0]                                  # first char only
        .replace({'n': '1', 'N': '1'})           # 'nan' -> treat as green
    )

    laps.to_csv(out_path,
                mode='w' if not header_written else 'a',
                header=not header_written,
                index=False)
    header_written = True
    total_rows += len(laps)

    if (i + 1) % 20 == 0:
        print(f"  Processed {i+1}/{len(lap_files)} races "
              f"({total_rows} rows written so far)...")

print(f"Saved {out_path}: {total_rows} total rows.")
sys.exit(0)
