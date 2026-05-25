"""
scripts/build_standings.py

Computes championship standings before each race from all_results.csv.
For the first race of a season, all drivers/constructors are on 0 points.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from config import DATA_DIR

results = pd.read_csv(os.path.join(DATA_DIR, 'all_results.csv'))
results['Position'] = pd.to_numeric(results['Position'], errors='coerce')
results['Points'] = pd.to_numeric(results['Points'], errors='coerce').fillna(0.0)

standings_rows = []
for (year, rnd), group in results.groupby(['Season', 'Round']):
    prior = results[(results['Season'] == year) & (results['Round'] < rnd)]
    driver_pts = prior.groupby('Abbreviation')['Points'].sum()
    team_pts = prior.groupby('TeamName')['Points'].sum()

    for _, row in group.iterrows():
        dp = driver_pts.get(row['Abbreviation'], 0.0)
        tp = team_pts.get(row['TeamName'], 0.0)
        standings_rows.append({
            'Season': year, 'Round': rnd,
            'RaceName': row['RaceName'],
            'Driver': row['Abbreviation'],
            'Team': row['TeamName'],
            'Position': row['Position'],
            'DriverPtsBefore': float(dp),
            'TeamPtsBefore': float(tp),
        })

standings = pd.DataFrame(standings_rows)
out = os.path.join(DATA_DIR, 'standings_before_race.csv')
standings.to_csv(out, index=False)
print(f"Saved {out} with {len(standings)} rows.")
