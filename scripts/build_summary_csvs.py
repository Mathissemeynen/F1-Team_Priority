"""
scripts/build_summary_csvs.py

Builds three summary CSV files from master_laps.csv for inspectability
and to support the race-level calibration approach.

1. master_strategy.csv  — one row per driver per race
2. master_circumstances.csv — one row per race with event lap lists
3. master_teams.csv — one row per team per race
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

CHUNK_SIZE = 100_000

def _find_periods(laps):
    """Return list of (start, end) tuples for contiguous blocks in lap list."""
    if not laps:
        return []
    laps = sorted(laps)
    periods, start = [], laps[0]
    for i in range(1, len(laps)):
        if laps[i] > laps[i-1] + 1:
            periods.append((start, laps[i-1]))
            start = laps[i]
    periods.append((start, laps[-1]))
    return periods


print("Reading master_laps.csv in chunks...")

# We need to accumulate all data grouped by (Season, Round, Driver)
# Use dicts to accumulate per race before writing
race_data   = {}   # (season, round) -> list of lap rows (as dicts, minimal cols)
driver_data = {}   # (season, round, driver) -> accumulated info

master_path = os.path.join(DATA_DIR, 'master_laps.csv')

needed_cols = [
    'Season', 'Round', 'RaceName', 'Driver', 'Team',
    'LapNumber', 'TotalLaps', 'Position', 'Compound', 'TyreLife',
    'PitInThisLap', 'PitOutThisLap', 'CompoundNextStint',
    'TrackStatus', 'Rainfall', 'RedFlagLap',
    'DriverPtsBefore', 'TeamPtsBefore',
    'IsLeadDriverA', 'IsLeadDriverB', 'IsSecondDriverA', 'IsSecondDriverB',
    'TeamA', 'TeamB', 'LeadDriverA', 'SecondDriverA', 'LeadDriverB', 'SecondDriverB',
    'StartsOnQ2Tyre',
]

# Only load columns that exist
sample = pd.read_csv(master_path, nrows=1)
use_cols = [c for c in needed_cols if c in sample.columns]

chunks = []
for chunk in pd.read_csv(master_path, chunksize=CHUNK_SIZE,
                          low_memory=False, usecols=use_cols):
    chunks.append(chunk)

print(f"Loaded {sum(len(c) for c in chunks)} rows. Assembling summaries...")
master = pd.concat(chunks, ignore_index=True)

def first_char_status(s):
    s = str(s).strip().replace('.0', '')
    return s[0] if s and s[0] != 'n' else '1'

master['TS1'] = master['TrackStatus'].apply(first_char_status)
master['PitInThisLap']  = master['PitInThisLap'].fillna(False).astype(bool)
master['PitOutThisLap'] = master['PitOutThisLap'].fillna(False).astype(bool)
master['Rainfall']      = master['Rainfall'].fillna(False).astype(bool)
master['RedFlagLap']    = master['RedFlagLap'].fillna(False).astype(bool) \
    if 'RedFlagLap' in master.columns else False

# ── 1. master_strategy.csv ────────────────────────────────────────────────────
print("Building master_strategy.csv...")

strategy_rows = []
for (season, rnd, driver), grp in master.groupby(['Season', 'Round', 'Driver']):
    grp = grp.sort_values('LapNumber')

    race_name   = grp['RaceName'].iloc[0]
    team        = grp['Team'].iloc[0]
    total_laps  = grp['TotalLaps'].iloc[0] if 'TotalLaps' in grp.columns else grp['LapNumber'].max()
    pts_before  = grp['DriverPtsBefore'].iloc[0] if 'DriverPtsBefore' in grp.columns else None
    team_pts    = grp['TeamPtsBefore'].iloc[0] if 'TeamPtsBefore' in grp.columns else None

    # Starting position: position on lap 1
    lap1 = grp[grp['LapNumber'] == 1]
    start_pos_val = lap1['Position'].iloc[0] if len(lap1) > 0 else None
    start_pos = int(start_pos_val) if pd.notna(start_pos_val) else None

    # Starting compound: compound on lap 1
    start_compound = str(lap1['Compound'].iloc[0]) if len(lap1) > 0 else None

    # Starting tyre was Q2 tyre?
    starts_q2 = bool(lap1['StartsOnQ2Tyre'].iloc[0]) \
        if (len(lap1) > 0 and 'StartsOnQ2Tyre' in lap1.columns) else False

    # Pit stop laps and compounds changed to
    pit_rows = grp[grp['PitInThisLap']].drop_duplicates(subset=['LapNumber'])
    pit_laps = pit_rows['LapNumber'].tolist()
    pit_compounds = pit_rows['CompoundNextStint'].tolist()
    pit_compounds = [str(c) if pd.notna(c) else 'UNKNOWN' for c in pit_compounds]

    # Final position
    last_pos_val = grp.iloc[-1]['Position'] if len(grp) > 0 else None
    final_pos = int(last_pos_val) if pd.notna(last_pos_val) else None

    # Laps completed
    laps_completed = int(grp['LapNumber'].max())

    # DNF flag: didn't complete full race distance
    dnf = laps_completed < (total_laps * 0.9) if pd.notna(total_laps) else False

    # Teammate
    teammate = None
    if 'LeadDriverA' in grp.columns:
        lead_a  = grp['LeadDriverA'].iloc[0]
        lead_b  = grp['LeadDriverB'].iloc[0]
        sec_a   = grp['SecondDriverA'].iloc[0] if 'SecondDriverA' in grp.columns else None
        sec_b   = grp['SecondDriverB'].iloc[0] if 'SecondDriverB' in grp.columns else None
        team_a  = grp['TeamA'].iloc[0]
        team_b  = grp['TeamB'].iloc[0]
        if team.strip().lower() == str(team_a).strip().lower():
            teammate = sec_a if driver == lead_a else lead_a
        elif team.strip().lower() == str(team_b).strip().lower():
            teammate = sec_b if driver == lead_b else lead_b

    strategy_rows.append({
        'Season':           season,
        'Round':            rnd,
        'RaceName':         race_name,
        'Driver':           driver,
        'Team':             team,
        'Teammate':         teammate,
        'DriverPtsBefore':  pts_before,
        'TeamPtsBefore':    team_pts,
        'StartPosition':    start_pos,
        'StartCompound':    start_compound,
        'StartsOnQ2Tyre':   starts_q2,
        'PitLaps':          str(pit_laps),      # stored as string repr of list
        'PitCompounds':     str(pit_compounds),
        'NStops':           len(pit_laps),
        'FinalPosition':    final_pos,
        'LapsCompleted':    laps_completed,
        'TotalLaps':        total_laps,
        'DNF':              dnf,
    })

strategy_df = pd.DataFrame(strategy_rows)
strat_path  = os.path.join(DATA_DIR, 'master_strategy.csv')
strategy_df.to_csv(strat_path, index=False)
print(f"Saved {strat_path}: {len(strategy_df)} rows.")

# ── 2. master_circumstances.csv ───────────────────────────────────────────────
print("Building master_circumstances.csv...")

circ_rows = []
for (season, rnd), grp in master.groupby(['Season', 'Round']):
    race_name  = grp['RaceName'].iloc[0]
    total_laps = grp['TotalLaps'].iloc[0] if 'TotalLaps' in grp.columns else grp['LapNumber'].max()

    # One status per lap (majority vote)
    lap_status = (grp.groupby('LapNumber')['TS1']
                  .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else '1')
                  .reset_index())
    lap_status.columns = ['LapNumber', 'TS1']

    sc_laps  = lap_status[lap_status['TS1'] == '4']['LapNumber'].tolist()
    vsc_laps = lap_status[lap_status['TS1'] == '6']['LapNumber'].tolist()
    yel_laps = lap_status[lap_status['TS1'] == '2']['LapNumber'].tolist()
    red_laps = lap_status[lap_status['TS1'] == '5']['LapNumber'].tolist()

    # Rain laps (any driver reporting rainfall on that lap)
    rain_lap_grp = grp.groupby('LapNumber')['Rainfall'].any()
    rain_laps = rain_lap_grp[rain_lap_grp].index.tolist()

    # Red flag laps from RedFlagLap column if available
    if 'RedFlagLap' in grp.columns:
        rf_grp    = grp.groupby('LapNumber')['RedFlagLap'].any()
        red_laps  = rf_grp[rf_grp].index.tolist()

    circ_rows.append({
        'Season':      season,
        'Round':       rnd,
        'RaceName':    race_name,
        'TotalLaps':   total_laps,
        'SCLaps':      str(sc_laps),
        'VSCLaps':     str(vsc_laps),
        'YellowLaps':  str(yel_laps),
        'RedFlagLaps': str(red_laps),
        'RainLaps':    str(rain_laps),
        'HadSC':       len(sc_laps) > 0,
        'HadVSC':      len(vsc_laps) > 0,
        'HadRain':     len(rain_laps) > 0,
        'HadRedFlag':  len(red_laps) > 0,
        'NSCPeriods':  len(_find_periods(sc_laps)),
    })

# Recompute with _find_periods (defined at top of file)
circ_rows_fixed = []
for (season, rnd), grp in master.groupby(['Season', 'Round']):
    race_name  = grp['RaceName'].iloc[0]
    total_laps = grp['TotalLaps'].iloc[0] if 'TotalLaps' in grp.columns else grp['LapNumber'].max()
    lap_status = (grp.groupby('LapNumber')['TS1']
                  .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else '1')
                  .reset_index())
    lap_status.columns = ['LapNumber', 'TS1']
    sc_laps  = sorted(lap_status[lap_status['TS1'] == '4']['LapNumber'].tolist())
    vsc_laps = sorted(lap_status[lap_status['TS1'] == '6']['LapNumber'].tolist())
    yel_laps = sorted(lap_status[lap_status['TS1'] == '2']['LapNumber'].tolist())
    red_laps = sorted(lap_status[lap_status['TS1'] == '5']['LapNumber'].tolist())
    rain_lap_grp = grp.groupby('LapNumber')['Rainfall'].any()
    rain_laps = sorted(rain_lap_grp[rain_lap_grp].index.tolist())
    if 'RedFlagLap' in grp.columns:
        rf_grp   = grp.groupby('LapNumber')['RedFlagLap'].any()
        red_laps = sorted(rf_grp[rf_grp].index.tolist())
    circ_rows_fixed.append({
        'Season': season, 'Round': rnd, 'RaceName': race_name,
        'TotalLaps':   total_laps,
        'SCLaps':      str(sc_laps),
        'VSCLaps':     str(vsc_laps),
        'YellowLaps':  str(yel_laps),
        'RedFlagLaps': str(red_laps),
        'RainLaps':    str(rain_laps),
        'HadSC':       len(sc_laps) > 0,
        'HadVSC':      len(vsc_laps) > 0,
        'HadRain':     len(rain_laps) > 0,
        'HadRedFlag':  len(red_laps) > 0,
        'NSCPeriods':  len(_find_periods(sc_laps)),
        'NVSCPeriods': len(_find_periods(vsc_laps)),
    })

circ_df   = pd.DataFrame(circ_rows_fixed)
circ_path = os.path.join(DATA_DIR, 'master_circumstances.csv')
circ_df.to_csv(circ_path, index=False)
print(f"Saved {circ_path}: {len(circ_df)} rows.")

# ── 3. master_teams.csv ───────────────────────────────────────────────────────
print("Building master_teams.csv...")

teams_rows = []
# Use the strategy_df we already built — join pairs of teammates
strat_indexed = strategy_df.set_index(['Season', 'Round', 'Driver'])

pairs_df = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))

for _, pair in pairs_df.iterrows():
    season = int(pair['Season'])
    rnd    = int(pair['Round'])

    for team_name, lead, second in [
        (pair['TeamA'], pair['LeadDriverA'], pair.get('SecondDriverA')),
        (pair['TeamB'], pair['LeadDriverB'], pair.get('SecondDriverB')),
    ]:
        def get_strat(driver):
            if not driver or pd.isna(driver):
                return {}
            try:
                return strat_indexed.loc[(season, rnd, driver)].to_dict()
            except KeyError:
                return {}

        lead_s   = get_strat(lead)
        second_s = get_strat(second) if second and pd.notna(second) else {}

        team_pts = lead_s.get('TeamPtsBefore', None)

        teams_rows.append({
            'Season':              season,
            'Round':               rnd,
            'RaceName':            pair['RaceName'],
            'Team':                team_name,
            'LeadDriver':          lead,
            'SecondDriver':        second,
            'LeadDriverPtsBefore': lead_s.get('DriverPtsBefore'),
            'SecondDriverPtsBefore': second_s.get('DriverPtsBefore'),
            'TeamPtsBefore':       team_pts,
            'LeadStartPos':        lead_s.get('StartPosition'),
            'SecondStartPos':      second_s.get('StartPosition'),
            'LeadStartCompound':   lead_s.get('StartCompound'),
            'SecondStartCompound': second_s.get('StartCompound'),
            'LeadNStops':          lead_s.get('NStops'),
            'SecondNStops':        second_s.get('NStops'),
            'LeadPitLaps':         lead_s.get('PitLaps', '[]'),
            'SecondPitLaps':       second_s.get('PitLaps', '[]'),
            'LeadPitCompounds':    lead_s.get('PitCompounds', '[]'),
            'SecondPitCompounds':  second_s.get('PitCompounds', '[]'),
            'LeadFinalPos':        lead_s.get('FinalPosition'),
            'SecondFinalPos':      second_s.get('FinalPosition'),
            'LeadDNF':             lead_s.get('DNF', False),
            'SecondDNF':           second_s.get('DNF', False),
        })

teams_df   = pd.DataFrame(teams_rows)
teams_path = os.path.join(DATA_DIR, 'master_teams.csv')
teams_df.to_csv(teams_path, index=False)
print(f"Saved {teams_path}: {len(teams_df)} rows.")

print("\nAll three summary CSVs built successfully.")
print(f"  master_strategy.csv:     {len(strategy_df)} driver-race observations")
print(f"  master_circumstances.csv: {len(circ_df)} race observations")
print(f"  master_teams.csv:         {len(teams_df)} team-race observations")
sys.exit(0)
