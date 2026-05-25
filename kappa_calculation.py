"""
scripts/update_fuel_kappa.py

Computes fuel_kpl per race using a speed-proxy calibration:

    κ_i = α × (circuit_length_km_i / fastest_dry_lap_i)

where:
  - circuit_length_km = race_distance_km / scheduled_laps
      race_distance = 305 km for all circuits, 260.286 km for Monaco
  - fastest_dry_lap = fastest lap time recorded under green flag dry
    conditions in that race (TrackStatus in {1,2}, Rainfall==False)
  - If a race was entirely wet, the fastest_dry_lap is imputed as the
    average of the same circuit's fastest_dry_lap in the two adjacent
    years (year-1 and year+1). If only one neighbour exists, that
    single value is used.
  - α is calibrated separately for 2020 (anomalous calendar) and all
    other seasons, so that the fastest circuit in each group uses
    exactly 110 kg starting fuel.

Red-flag corrections handle races stopped before scheduled distance.
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

CIRC_PATH  = os.path.join(DATA_DIR, 'master_circumstances.csv')
OUT_PARAMS = os.path.join(DATA_DIR, 'circuit_params.csv')

MONACO_DISTANCE_KM  = 260.286
DEFAULT_DISTANCE_KM = 305.0
MAX_FUEL_KG         = 110.0

RED_FLAG_SCHEDULED = {
    (2021, 12): 44,   # Belgian GP: stopped after 2 laps, scheduled 44
    (2022, 18): 53,   # Japanese GP: stopped after 29 laps, scheduled 53
}

# ── Load master_circumstances ─────────────────────────────────────────────
circ = pd.read_csv(CIRC_PATH)

circ['ScheduledLaps'] = circ.apply(
    lambda r: RED_FLAG_SCHEDULED.get(
        (int(r['Season']), int(r['Round'])),
        int(r['TotalLaps']) if pd.notna(r['TotalLaps']) else None
    ), axis=1
).astype(float)

circ['RaceDistance_km'] = circ['RaceName'].apply(
    lambda n: MONACO_DISTANCE_KM if 'Monaco' in str(n) else DEFAULT_DISTANCE_KM
)
circ['CircuitLength_km'] = circ['RaceDistance_km'] / circ['ScheduledLaps']

# ── Compute fastest dry lap per race from lap files ───────────────────────
print("Reading lap files for fastest dry lap times...")
fastest_dry = {}   # (Season, Round) -> fastest dry LapTime_sec

lap_files = glob.glob(os.path.join(DATA_DIR, 'laps_*.csv'))
for fpath in sorted(lap_files):
    fname = os.path.basename(fpath)
    parts = fname.replace('laps_', '').replace('.csv', '').split('_')
    if len(parts) != 2:
        continue
    try:
        season, rnd = int(parts[0]), int(parts[1])
    except ValueError:
        continue

    try:
        cols = ['LapTime_sec', 'TrackStatus', 'Rainfall',
                'PitInThisLap', 'PitOutThisLap', 'IsAccurate']
        df = pd.read_csv(fpath, usecols=lambda c: c in cols,
                         low_memory=False)
    except Exception as e:
        print(f"  Could not read {fname}: {e}")
        continue

    # Green flag laps only (TrackStatus 1=green, 2=yellow but not SC)
    if 'TrackStatus' in df.columns:
        df = df[df['TrackStatus'].isin([1, 2])]

    # Dry laps only
    if 'Rainfall' in df.columns:
        df['Rainfall'] = df['Rainfall'].astype(str).str.lower()
        df = df[df['Rainfall'].isin(['false', '0', 'nan', ''])]

    # Exclude pit laps
    for col in ['PitInThisLap', 'PitOutThisLap']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower()
            df = df[~df[col].isin(['true', '1'])]

    if 'LapTime_sec' not in df.columns or df.empty:
        continue

    df['LapTime_sec'] = pd.to_numeric(df['LapTime_sec'], errors='coerce')
    df = df.dropna(subset=['LapTime_sec'])
    df = df[df['LapTime_sec'] > 60]   # sanity filter: no lap < 60s

    if df.empty:
        fastest_dry[(season, rnd)] = np.nan
    else:
        fastest_dry[(season, rnd)] = float(df['LapTime_sec'].min())

print(f"  Got fastest dry lap for {sum(pd.notna(v) for v in fastest_dry.values())} "
      f"/ {len(fastest_dry)} races")

# ── Attach fastest dry lap to circ ────────────────────────────────────────
circ['FastestDryLap'] = circ.apply(
    lambda r: fastest_dry.get((int(r['Season']), int(r['Round'])), np.nan),
    axis=1
)

# ── Impute wet/missing races from adjacent years ──────────────────────────
# Group by RaceName — for each race with no dry lap, use average of
# same circuit in year-1 and year+1
dry_by_circuit = {}  # RaceName -> {year: fastest_dry_lap}
for _, r in circ.iterrows():
    if pd.notna(r['FastestDryLap']):
        dry_by_circuit.setdefault(r['RaceName'], {})[int(r['Season'])] = \
            r['FastestDryLap']

n_imputed = 0
for idx, row in circ.iterrows():
    if pd.notna(row['FastestDryLap']):
        continue
    race  = row['RaceName']
    year  = int(row['Season'])
    known = dry_by_circuit.get(race, {})
    neighbours = [known[y] for y in [year-1, year+1] if y in known]
    if neighbours:
        imputed = float(np.mean(neighbours))
        circ.at[idx, 'FastestDryLap'] = imputed
        n_imputed += 1
        print(f"  Imputed {race} {year}: {imputed:.3f}s "
              f"(from {[y for y in [year-1,year+1] if y in known]})")
    else:
        # Last resort: use circuit median across all years
        all_vals = list(known.values())
        if all_vals:
            circ.at[idx, 'FastestDryLap'] = float(np.median(all_vals))
            n_imputed += 1
            print(f"  Imputed {race} {year}: {np.median(all_vals):.3f}s "
                  f"(circuit median)")

print(f"  Imputed {n_imputed} wet/missing races")
print()

# ── Speed proxy ───────────────────────────────────────────────────────────
circ['SpeedProxy'] = circ['CircuitLength_km'] / circ['FastestDryLap']

# ── Calibrate α separately for 2020 and all other seasons ─────────────────
def calibrate_group(df, label):
    valid = df.dropna(subset=['SpeedProxy'])
    valid = valid[valid['SpeedProxy'] > 0].copy()
    valid['StartingFuelProxy'] = valid['SpeedProxy'] * valid['ScheduledLaps']
    idx_max = valid['StartingFuelProxy'].idxmax()
    max_row = valid.loc[idx_max]
    alpha   = MAX_FUEL_KG / float(max_row['StartingFuelProxy'])
    print(f"Calibrating α for {label}:")
    print(f"  Anchor: {max_row['RaceName']} {int(max_row['Season'])}")
    print(f"  CircuitLength : {max_row['CircuitLength_km']:.4f} km")
    print(f"  FastestDryLap : {max_row['FastestDryLap']:.3f} s")
    print(f"  SpeedProxy    : {max_row['SpeedProxy']:.6f} km/s")
    print(f"  ScheduledLaps : {int(max_row['ScheduledLaps'])}")
    print(f"  α             : {alpha:.6f}")
    print()
    return alpha

alpha_2020  = calibrate_group(circ[circ['Season'] == 2020], '2020')
alpha_other = calibrate_group(circ[circ['Season'] != 2020], 'all other seasons')

circ['alpha']         = circ['Season'].apply(
    lambda s: alpha_2020 if s == 2020 else alpha_other)
circ['fuel_kpl']      = circ['alpha'] * circ['SpeedProxy']
circ['StartingFuel_kg'] = circ['fuel_kpl'] * circ['ScheduledLaps']

# ── Show results ──────────────────────────────────────────────────────────
print("Results (sorted by starting fuel, descending):")
show = circ[['Season', 'RaceName', 'ScheduledLaps', 'CircuitLength_km',
             'FastestDryLap', 'SpeedProxy', 'fuel_kpl', 'StartingFuel_kg']]
show = show.drop_duplicates(subset=['RaceName','Season'])\
           .sort_values('StartingFuel_kg', ascending=False)
print(show.to_string(index=False))
print()
print(f"Starting fuel range : {circ['StartingFuel_kg'].min():.2f} – "
      f"{circ['StartingFuel_kg'].max():.2f} kg")
print(f"fuel_kpl range      : {circ['fuel_kpl'].min():.4f} – "
      f"{circ['fuel_kpl'].max():.4f} kg/lap")

# ── Write circuit_params.csv ──────────────────────────────────────────────
cp = circ[['Season', 'Round', 'RaceName', 'ScheduledLaps',
           'RaceDistance_km', 'CircuitLength_km',
           'FastestDryLap', 'SpeedProxy',
           'fuel_kpl', 'StartingFuel_kg']].copy()
cp = cp.rename(columns={'ScheduledLaps': 'laps'})
cp = cp.sort_values(['Season', 'Round']).reset_index(drop=True)
cp.to_csv(OUT_PARAMS, index=False)
