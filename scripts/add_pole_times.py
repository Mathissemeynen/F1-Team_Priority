"""
scripts/add_pole_times.py

Fetches pole position lap time from FastF1 qualifying data for every race
in master_circumstances.csv and adds a PoleTime_sec column.

Run from project root:
    python scripts/add_pole_times.py

Resumes automatically — skips races where PoleTime_sec is already populated.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR, CACHE_DIR

import fastf1
fastf1.Cache.enable_cache(CACHE_DIR)

CIRC_PATH = os.path.join(DATA_DIR, 'master_circumstances.csv')
circ = pd.read_csv(CIRC_PATH)

if 'PoleTime_sec' not in circ.columns:
    circ['PoleTime_sec'] = np.nan

# Only process races without pole time yet
todo = circ[circ['PoleTime_sec'].isna()].copy()
print(f"Fetching pole times for {len(todo)} races...")

for idx, row in todo.iterrows():
    season = int(row['Season'])
    rnd    = int(row['Round'])
    race   = str(row['RaceName'])

    try:
        quali = fastf1.get_session(season, rnd, 'Q')
        quali.load(laps=True, telemetry=False, weather=False, messages=False)
        laps = quali.laps.pick_fastest()
        if laps is not None and hasattr(laps, 'LapTime'):
            pole_sec = laps.LapTime.total_seconds()
        else:
            # Fallback: min lap time across all Q laps
            all_laps = quali.laps
            valid = all_laps[all_laps['LapTime'].notna()]['LapTime']
            pole_sec = valid.min().total_seconds() if len(valid) > 0 else np.nan

        circ.at[idx, 'PoleTime_sec'] = round(float(pole_sec), 3)
        print(f"  {season} R{rnd:02d} {race}: {pole_sec:.3f}s")

    except Exception as e:
        print(f"  {season} R{rnd:02d} {race}: FAILED — {e}")
        circ.at[idx, 'PoleTime_sec'] = np.nan

    # Save after every race (resume-safe)
    circ.to_csv(CIRC_PATH, index=False)

n_ok  = circ['PoleTime_sec'].notna().sum()
n_tot = len(circ)
print(f"\nDone. {n_ok}/{n_tot} races have PoleTime_sec.")
print(f"Sample:")
print(circ[['Season','Round','RaceName','PoleTime_sec']].dropna().head(10).to_string())
