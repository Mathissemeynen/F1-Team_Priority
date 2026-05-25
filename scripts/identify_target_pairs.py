"""
scripts/identify_target_pairs.py

For each race, identifies the two target constructors (TeamA and TeamB)
based on championship standings entering that race.

Rules (as per methodology):
- Lead driver of Constructor A = driver ranked P1 in WDC.
- Lead driver of Constructor B = driver ranked P2 in WDC.
- If P1 and P2 are teammates:
    - P2 driver becomes the second driver of Constructor A (d2a).
    - P3 driver becomes the lead driver of Constructor B (d1b).
    - Constructor B = the team of the P3 driver.
- For the first race of the season (everyone on 0 points):
    use qualifying grid order instead.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from config import DATA_DIR

standings = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
results = pd.read_csv(os.path.join(DATA_DIR, 'all_results.csv'))

# Build qualifying grid order as a fallback for the first race
# We don't have a separate qualifying file here, so for first-race ties we use
# alphabetical driver code order as a tie-break (conservative fallback).
# If you want exact qualifying order, load the Q session separately.

pairs = []

for (year, rnd, racename), group in standings.groupby(['Season', 'Round', 'RaceName']):
    group = group.copy()

    # Check if this is effectively round 1 (all points = 0)
    is_first_race = group['DriverPtsBefore'].sum() == 0.0

    if is_first_race:
        # Use grid position from results as proxy for qualifying order
        race_results = results[(results['Season'] == year) & (results['Round'] == rnd)].copy()
        race_results['GridPos'] = pd.to_numeric(
            race_results.get('GridPosition', race_results['Position']), errors='coerce'
        ).fillna(99)
        sorted_drivers = race_results.sort_values('GridPos')
    else:
        sorted_drivers = group.sort_values('DriverPtsBefore', ascending=False)
        sorted_drivers = sorted_drivers.rename(columns={'Driver': 'Abbreviation', 'Team': 'TeamName'})

    # Collect top drivers ensuring different teams
    seen_teams = []
    top = []
    for _, row in sorted_drivers.iterrows():
        driver_code = row.get('Abbreviation', row.get('Driver', ''))
        team_name = row.get('TeamName', row.get('Team', ''))
        top.append({'driver': driver_code, 'team': team_name})
        if team_name not in [t['team'] for t in seen_teams]:
            seen_teams.append({'driver': driver_code, 'team': team_name})
        if len(seen_teams) >= 2 and len(top) >= 2:
            break

    if len(seen_teams) < 2:
        print(f"Could not determine two distinct teams for {year} R{rnd}. Skipping.")
        continue

    # Determine if P1 and P2 are teammates
    p1 = top[0] if len(top) > 0 else None
    p2 = top[1] if len(top) > 1 else None

    if p1 is None or p2 is None:
        continue

    teammates = (p1['team'] == p2['team'])

    if teammates:
        # P1 and P2 from same team → P2 becomes d2a, find P3 from different team
        p3 = None
        for d in top[2:]:
            if d['team'] != p1['team']:
                p3 = d
                break
        if p3 is None:
            print(f"Could not find P3 from different team for {year} R{rnd}. Skipping.")
            continue

        # Find the remaining driver of TeamA (the one who is NOT the lead driver)
        # d2a is p2 (second-placed driver from same team as p1)
        pairs.append({
            'Season': year, 'Round': rnd, 'RaceName': racename,
            'TeamA': p1['team'],
            'LeadDriverA': p1['driver'],
            'SecondDriverA': p2['driver'],
            'TeamB': p3['team'],
            'LeadDriverB': p3['driver'],
            'SecondDriverB': None,  # filled by build_master from results data
        })
    else:
        # P1 and P2 from different teams — standard case
        pairs.append({
            'Season': year, 'Round': rnd, 'RaceName': racename,
            'TeamA': p1['team'],
            'LeadDriverA': p1['driver'],
            'SecondDriverA': None,
            'TeamB': p2['team'],
            'LeadDriverB': p2['driver'],
            'SecondDriverB': None,
        })

pairs_df = pd.DataFrame(pairs)

# Fill in second drivers by finding the other driver from each team in results
for idx, row in pairs_df.iterrows():
    race_drivers = results[
        (results['Season'] == row['Season']) &
        (results['Round'] == row['Round'])
    ]

    if pd.isna(row['SecondDriverA']) or row['SecondDriverA'] is None:
        team_a_drivers = race_drivers[race_drivers['TeamName'] == row['TeamA']]['Abbreviation'].tolist()
        others = [d for d in team_a_drivers if d != row['LeadDriverA']]
        pairs_df.at[idx, 'SecondDriverA'] = others[0] if others else None

    if pd.isna(row['SecondDriverB']) or row['SecondDriverB'] is None:
        team_b_drivers = race_drivers[race_drivers['TeamName'] == row['TeamB']]['Abbreviation'].tolist()
        others = [d for d in team_b_drivers if d != row['LeadDriverB']]
        pairs_df.at[idx, 'SecondDriverB'] = others[0] if others else None

out = os.path.join(DATA_DIR, 'target_pairs.csv')
pairs_df.to_csv(out, index=False)
print(f"Saved {out} with {len(pairs_df)} races.")
print(pairs_df[['Season', 'Round', 'TeamA', 'LeadDriverA', 'TeamB', 'LeadDriverB']].to_string())
