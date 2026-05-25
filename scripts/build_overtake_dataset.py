"""
scripts/build_overtake_dataset.py

New features vs previous version:
  RollingPaceDelta  — average pace delta over the last 5 laps for this pair.
                      Addresses the "stuck in dirty air" problem: a car that
                      has been faster for 5 consecutive laps but hasn't overtaken
                      yet is more likely to complete a pass than one that was
                      only faster on the previous lap.
                      Computed as the mean of (lt_behind - lt_ahead) over the
                      last min(5, available) laps for this pair.

  ChampPosDelta     — championship position of driver behind MINUS championship
                      position of driver ahead. Positive = behind driver is
                      ranked lower (worse). Better-ranked drivers in faster cars
                      tend to find overtaking opportunities more aggressively.
                      Uses DriverChampPos from standings_before_race.csv.
                      Missing = 0 (neutral).

Retained features:
  PaceDelta, GapToAhead, TyreDelta, LapFraction, WheelEra,
  Season_f, CircuitOTRate
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

OUT_PATH      = os.path.join(DATA_DIR, 'overtake_dataset.csv')
DRS_THRESHOLD = 3.0
HARDNESS      = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']
ROLLING_WINDOW = 5  # laps for rolling pace delta

print("Loading standings for championship positions...")
standings = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
standings['Season'] = standings['Season'].astype(int)
standings['Round']  = standings['Round'].astype(int)
# Position column already holds championship position before the race
champ_lookup = standings.set_index(
    ['Season', 'Round', 'Driver'])['Position'].to_dict()
print(f"  {len(champ_lookup):,} driver-race standings entries")

print("Building overtake dataset...")
lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))

all_rows = []

for fpath in lap_files:
    laps = pd.read_csv(fpath, low_memory=False)
    if len(laps) == 0:
        continue

    season   = int(laps['Season'].iloc[0])
    rnd      = int(laps['Round'].iloc[0])
    racename = str(laps['RaceName'].iloc[0])
    total    = int(laps['LapNumber'].max())

    for c in ['LapTime_sec','Position','GapToAhead_sec','TyreLife','LapNumber']:
        laps[c] = pd.to_numeric(laps[c], errors='coerce')

    def to_bool(s):
        return s.astype(str).str.lower().isin(['true','1','1.0'])

    for c in ['PitInThisLap','PitOutThisLap']:
        laps[c] = to_bool(laps.get(
            c, pd.Series(['false']*len(laps), index=laps.index)))

    laps['TrackStatus'] = pd.to_numeric(
        laps['TrackStatus'], errors='coerce').fillna(1).astype(int)
    laps['ts_green'] = laps['TrackStatus'].isin([1, 2])

    dry = [c for c in laps['Compound'].dropna().unique() if c in HARDNESS]
    rmap = {c: i+1 for i, c in enumerate(
        sorted(dry, key=lambda c: HARDNESS.index(c) if c in HARDNESS else 99))}
    laps['CompoundRank'] = laps['Compound'].map(rmap)

    wheel_era = int(season >= 2022)

    # Pre-build per-lap indexed lookups for speed
    lap_index = {lap: grp.set_index('Driver')
                 for lap, grp in laps.groupby('LapNumber')}

    # Build pace delta history per (drv_behind, drv_ahead) pair
    pair_pace_history: dict = {}  # (behind, ahead) -> list of (lt_behind - lt_ahead)

    for lap in range(2, total + 1):
        curr = lap_index.get(lap)
        prev = lap_index.get(lap - 1)

        if curr is None or prev is None or len(curr) < 2 or len(prev) < 2:
            continue

        if not (curr['ts_green'].all() and prev['ts_green'].all()):
            # Still update pace history on non-green laps so we don't lose context
            common = curr.index.intersection(prev.index)
            prev_sorted = prev.loc[common].sort_values('Position')
            for i in range(len(prev_sorted) - 1):
                db = prev_sorted.index[i + 1]
                da = prev_sorted.index[i]
                lt_b = prev.loc[db, 'LapTime_sec'] if db in prev.index else np.nan
                lt_a = prev.loc[da, 'LapTime_sec'] if da in prev.index else np.nan
                if pd.notna(lt_b) and pd.notna(lt_a):
                    key = (db, da)
                    if key not in pair_pace_history:
                        pair_pace_history[key] = []
                    pair_pace_history[key].append(float(lt_b) - float(lt_a))
            continue

        common = curr.index.intersection(prev.index)
        if len(common) < 2:
            continue

        curr_c = curr.loc[common]
        prev_c = prev.loc[common]
        prev_sorted = prev_c.sort_values('Position')

        for i in range(len(prev_sorted) - 1):
            drv_behind = prev_sorted.index[i + 1]
            drv_ahead  = prev_sorted.index[i]

            if drv_behind not in curr_c.index or drv_ahead not in curr_c.index:
                continue

            gap = prev_c.loc[drv_behind, 'GapToAhead_sec']
            if pd.isna(gap) or gap >= DRS_THRESHOLD or gap == 999:
                # Still update history
                lt_b = prev_c.loc[drv_behind, 'LapTime_sec']
                lt_a = prev_c.loc[drv_ahead, 'LapTime_sec']
                if pd.notna(lt_b) and pd.notna(lt_a):
                    key = (drv_behind, drv_ahead)
                    pair_pace_history.setdefault(key, []).append(
                        float(lt_b) - float(lt_a))
                continue

            # Exclude pit laps
            skip = False
            for drv in [drv_behind, drv_ahead]:
                r_curr = curr_c.loc[drv]
                r_prev = prev_c.loc[drv]
                if (r_curr['PitInThisLap'] or r_curr['PitOutThisLap'] or
                        r_prev['PitInThisLap'] or r_prev['PitOutThisLap']):
                    skip = True
                    break
            if skip:
                continue

            pos_behind_prev = prev_c.loc[drv_behind, 'Position']
            pos_behind_curr = curr_c.loc[drv_behind, 'Position']
            pos_ahead_prev  = prev_c.loc[drv_ahead,  'Position']
            pos_ahead_curr  = curr_c.loc[drv_ahead,  'Position']

            if any(pd.isna([pos_behind_prev, pos_behind_curr,
                             pos_ahead_prev,  pos_ahead_curr])):
                continue

            overtake = int(pos_behind_curr < pos_behind_prev and
                           pos_ahead_curr  > pos_ahead_prev)

            lt_behind = prev_c.loc[drv_behind, 'LapTime_sec']
            lt_ahead  = prev_c.loc[drv_ahead,  'LapTime_sec']
            pace_delta = (float(lt_behind) - float(lt_ahead)
                          if pd.notna(lt_behind) and pd.notna(lt_ahead)
                          else np.nan)

            # Update rolling history BEFORE computing (so current lap not included)
            key = (drv_behind, drv_ahead)
            history = pair_pace_history.get(key, [])
            rolling_pd = float(np.mean(history[-ROLLING_WINDOW:])) \
                if len(history) >= 1 else pace_delta
            # Now append current lap's delta
            if pd.notna(pace_delta):
                pair_pace_history.setdefault(key, []).append(pace_delta)

            tl_behind = prev_c.loc[drv_behind, 'TyreLife']
            tl_ahead  = prev_c.loc[drv_ahead,  'TyreLife']

            # Championship position delta
            cp_behind = champ_lookup.get((season, rnd, drv_behind), np.nan)
            cp_ahead  = champ_lookup.get((season, rnd, drv_ahead),  np.nan)
            champ_pos_delta = (float(cp_behind) - float(cp_ahead)
                               if pd.notna(cp_behind) and pd.notna(cp_ahead)
                               else 0.0)

            all_rows.append({
                'Season':           season,
                'Round':            rnd,
                'RaceName':         racename,
                'Lap':              lap,
                'LapFraction':      lap / total,
                'DriverBehind':     drv_behind,
                'DriverAhead':      drv_ahead,
                'GapToAhead':       float(gap),
                'PaceDelta':        pace_delta,
                'RollingPaceDelta': rolling_pd,
                'TyreDelta':       (float(tl_behind) - float(tl_ahead)
                                    if pd.notna(tl_behind) and pd.notna(tl_ahead)
                                    else np.nan),
                'ChampPosDelta':    champ_pos_delta,
                'Season_f':         season,
                'WheelEra':         wheel_era,
                'OvertakeOccurred': overtake,
            })

dataset = pd.DataFrame(all_rows)
print(f"Total observations: {len(dataset):,}")
print(f"Overtake rate: {dataset['OvertakeOccurred'].mean()*100:.2f}%")

# ── Train/Val/Test split (before computing CircuitOTRate) ─────────────────────
rng = np.random.default_rng(42)
races = dataset[['Season','Round','RaceName']].drop_duplicates().reset_index(drop=True)
races['Split'] = 'train'
for s in races['Season'].unique():
    idx = races[races['Season'] == s].index.tolist()
    rng.shuffle(idx)
    n = len(idx)
    nv = max(1, round(n * 0.15))
    nt = max(1, round(n * 0.15))
    races.loc[idx[:nv],      'Split'] = 'val'
    races.loc[idx[nv:nv+nt], 'Split'] = 'test'
dataset = dataset.merge(races[['Season','Round','Split']],
                        on=['Season','Round'], how='left')

# ── CircuitOTRate — training races only ───────────────────────────────────────
train_mask   = dataset['Split'] == 'train'
circuit_rate = (dataset[train_mask]
                .groupby('RaceName')['OvertakeOccurred']
                .mean()
                .rename('CircuitOTRate'))
global_mean  = float(dataset[train_mask]['OvertakeOccurred'].mean())
dataset['CircuitOTRate'] = dataset['RaceName'].map(circuit_rate).fillna(global_mean)

print(f"\nCircuit overtake rates (training, top 8 / bottom 5):")
sr = circuit_rate.sort_values(ascending=False)
print("  Easiest:")
for name, rate in sr.head(8).items():
    print(f"    {name}: {rate*100:.2f}%")
print("  Hardest:")
for name, rate in sr.tail(5).items():
    print(f"    {name}: {rate*100:.2f}%")

print(f"\nNull rates:")
for c in ['PaceDelta','RollingPaceDelta','GapToAhead','TyreDelta','ChampPosDelta']:
    print(f"  {c}: {100*dataset[c].isna().mean():.1f}%")

print(f"\nSplit distribution:")
print(dataset.groupby('Split').size().to_string())

dataset.to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")