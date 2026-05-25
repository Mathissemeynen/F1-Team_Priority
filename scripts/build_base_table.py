import os
os.environ["PYTHONIOENCODING"] = "utf-8"
"""
scripts/build_base_table.py

Assembles the final regression-ready base table.
Reads master_laps.csv in chunks to avoid OOM errors.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR, BASE_TABLE_DIR, POINTS_SYSTEMS

istp     = pd.read_csv(os.path.join(os.path.dirname(__file__),
                                     '..', 'calibration', 'istp_results.csv'))
pairs    = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
standings= pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))

istp = istp[istp['rationalised'] == True].copy()
print(f"Rationalised ISTP intervals: {len(istp)}")

# Build fast lookups
standings_lookup = standings.set_index(
    ['Season', 'Round', 'Driver'])['DriverPtsBefore']
team_standings   = (standings.drop_duplicates(['Season', 'Round', 'Team'])
                   .set_index(['Season', 'Round', 'Team'])['TeamPtsBefore'])

def get_driver_pts(season, rnd, driver):
    try:    return float(standings_lookup.loc[(season, rnd, driver)])
    except: return 0.0

def get_team_pts(season, rnd, team):
    try:    return float(team_standings.loc[(season, rnd, team)])
    except: return 0.0

# Build position lookup from master_laps in chunks
print("Building position lookup from master_laps.csv (chunked)...")
pos_lookup = {}   # (season, round, driver, lap) -> position
master_path = os.path.join(DATA_DIR, 'master_laps.csv')
for chunk in pd.read_csv(master_path, chunksize=100_000, low_memory=False,
                          usecols=['Season','Round','Driver','LapNumber','Position']):
    for _, row in chunk.iterrows():
        key = (int(row['Season']), int(row['Round']),
               str(row['Driver']), int(row['LapNumber']))
        pos_lookup[key] = int(row['Position']) if pd.notna(row['Position']) else 20
print(f"Position lookup built: {len(pos_lookup)} entries.")

def get_pos(season, rnd, driver, lap):
    return pos_lookup.get((season, rnd, str(driver), lap), 20)

# Merge pair info onto istp
base = istp.merge(pairs, on=['Season', 'Round'], how='left',
                  suffixes=('', '_pair'))
if 'RaceName_pair' in base.columns:
    base['RaceName'] = base['RaceName'].fillna(base['RaceName_pair'])
    base = base.drop(columns=['RaceName_pair'], errors='ignore')

print(f"Building base table from {len(base)} observations...")

rows_out = []
for _, row in base.iterrows():
    season = int(row['Season'])
    rnd    = int(row['Round'])
    lap    = int(row['Lap'])
    d1a    = str(row['LeadDriverA'])
    d2a    = str(row.get('SecondDriverA', ''))
    d1b    = str(row['LeadDriverB'])
    d2b    = str(row.get('SecondDriverB', ''))
    team_a = str(row['TeamA'])
    team_b = str(row['TeamB'])

    pts_d1a    = get_driver_pts(season, rnd, d1a)
    pts_d2a    = get_driver_pts(season, rnd, d2a)
    pts_d1b    = get_driver_pts(season, rnd, d1b)
    pts_team_a = get_team_pts(season, rnd, team_a)
    pts_team_b = get_team_pts(season, rnd, team_b)

    ps = POINTS_SYSTEMS.get(season, POINTS_SYSTEMS[2021])
    def pts(pos): return ps.get(int(pos), 0)

    pos_d1a = get_pos(season, rnd, d1a, lap)
    pos_d2a = get_pos(season, rnd, d2a, lap) if d2a else 20
    pos_d1b = get_pos(season, rnd, d1b, lap)
    pos_d2b = get_pos(season, rnd, d2b, lap) if d2b else 20

    atis_driver      = pts(pos_d1a) - pts(pos_d1b)
    atis_constructor = (pts(pos_d1a) + pts(pos_d2a)) - (pts(pos_d1b) + pts(pos_d2b))

    races_rem = int(row.get('RacesRemaining', 0))
    if pd.isna(races_rem): races_rem = 0

    rows_out.append({
        'Season': season, 'Round': rnd,
        'RaceName': row.get('RaceName', ''),
        'Lap': lap,
        'TeamA': team_a, 'TeamB': team_b,
        'LeadDriverA': d1a, 'SecondDriverA': d2a,
        'LeadDriverB': d1b, 'SecondDriverB': d2b,
        'tp_low':  float(row['tp_low']),
        'tp_high': float(row['tp_high']),
        'tp_midpoint':      (float(row['tp_low']) + float(row['tp_high'])) / 2.0,
        'tp_interval_width': float(row['tp_high']) - float(row['tp_low']),
        'rival_driver_delta':    pts_d1a - pts_d1b,
        'inter_team_delta':      pts_team_a - pts_team_b,
        'intra_team_delta':      pts_d1a - pts_d2a,
        'races_remaining':       int(races_rem),
        'atis_driver_delta':     atis_driver,
        'atis_constructor_delta': atis_constructor,
        'd1a_pit_observed': bool(row.get('d1a_pit_observed', False)),
        'd2a_pit_observed': bool(row.get('d2a_pit_observed', False)),
        'pos_d1a': pos_d1a, 'pos_d2a': pos_d2a,
        'pos_d1b': pos_d1b, 'pos_d2b': pos_d2b,
    })

base_table = pd.DataFrame(rows_out)

# Validation
print("\n-- Validation --")
n = len(base_table)
print(f"Total observations  : {n}")
ok = (base_table['tp_low'] <= base_table['tp_high']).sum()
print(f"tp_low <= tp_high   : {ok}/{n}")
pred_cols = ['rival_driver_delta','inter_team_delta','intra_team_delta',
             'races_remaining','atis_driver_delta','atis_constructor_delta']
miss = base_table[pred_cols].isna().sum()
print(f"Missing per predictor:\n{miss}")
if n < 200:
    print(f"WARNING: only {n} observations — regression may be unreliable.")

mid = base_table['tp_midpoint']
print(f"TP midpoint: mean={mid.mean():.3f} std={mid.std():.3f} "
      f"min={mid.min():.3f} max={mid.max():.3f}")

print("-- Summary statistics --")
summary = base_table[pred_cols + ['tp_low','tp_high','tp_midpoint',
                                   'tp_interval_width']].describe().T
print(summary.to_string())

os.makedirs(BASE_TABLE_DIR, exist_ok=True)
out = os.path.join(BASE_TABLE_DIR, 'base_table_final.csv')
base_table.to_csv(out, index=False)
summary.to_csv(os.path.join(BASE_TABLE_DIR, 'base_table_summary_stats.csv'))
print(f"\nSaved {out}")
sys.exit(0)
