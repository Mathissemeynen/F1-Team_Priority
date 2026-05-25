"""
scripts/estimate_tyre_params.py

Fits a two-piece linear tyre degradation model for each (race, compound) pair.

Predictors: TyreAge (two-piece), FuelLoad_kg, GapToAhead_sec.
Gap is included as a continuous predictor (not just a filter) now that
reliable LapStartTime-derived gap values are available for all seasons.
Laps with gap < DIRTY_AIR_THRESHOLD are still excluded as the regression
is intended to capture the marginal dirty air effect, not fit on laps
where the car is deeply embedded in another car's turbulent wake.

Estimation is restricted to the four target drivers per race.
"""
import sys, os, glob, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import statsmodels.api as sm
from config import DATA_DIR, MIN_DEG_SAMPLE, DRY_COMPOUNDS

warnings.filterwarnings('ignore')

DIRTY_AIR_THRESHOLD = 2.0   # seconds — laps closer than this excluded
MIN_WET_RACES = 3

circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
pairs = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))

lap_files = glob.glob(os.path.join(DATA_DIR, 'laps_*.csv'))
if not lap_files:
    print("No laps_*.csv files found.")
    sys.exit(1)

all_params = []
wet_multipliers = []

for f in lap_files:
    laps = pd.read_csv(f, low_memory=False)
    racename = laps['RaceName'].iloc[0]
    season   = int(laps['Season'].iloc[0])
    rnd      = int(laps['Round'].iloc[0])

    # Restrict to target drivers
    race_pairs = pairs[(pairs['Season'] == season) & (pairs['Round'] == rnd)]
    if len(race_pairs) == 0:
        continue
    pair = race_pairs.iloc[0]
    target_drivers = {
        pair.get('LeadDriverA'),  pair.get('SecondDriverA'),
        pair.get('LeadDriverB'),  pair.get('SecondDriverB'),
    }
    target_drivers = {d for d in target_drivers if pd.notna(d)}
    laps = laps[laps['Driver'].isin(target_drivers)].copy()
    if len(laps) == 0:
        continue

    # Circuit fuel params
    cp = circuit_params[circuit_params['RaceName'] == racename]
    if len(cp) == 0:
        print(f"No circuit params for {racename}. Skipping.")
        continue
    kappa = float(cp['fuel_kpl'].values[0])
    total_laps    = laps['LapNumber'].max()
    starting_fuel = kappa * total_laps + 1.20 * 0.72
    laps['FuelLoad_kg'] = starting_fuel - kappa * (laps['LapNumber'] - 1)

    # Lap time
    if 'LapTime_sec' not in laps.columns:
        laps['LapTime_sec'] = pd.to_timedelta(
            laps.get('LapTime', pd.Series(dtype=str)), errors='coerce'
        ).dt.total_seconds()
    laps['LapTime_sec'] = pd.to_numeric(laps['LapTime_sec'], errors='coerce')

    race_median = laps['LapTime_sec'].median()
    if pd.isna(race_median):
        continue

    for col in ['PitInThisLap', 'PitOutThisLap', 'RedFlagLap']:
        if col in laps.columns:
            laps[col] = laps[col].fillna(False).astype(bool)
        else:
            laps[col] = False

    if 'GapToAhead_sec' not in laps.columns:
        laps['GapToAhead_sec'] = 999.0
    laps['GapToAhead_sec'] = pd.to_numeric(
        laps['GapToAhead_sec'], errors='coerce'
    ).fillna(999.0)

    # Clean lap filter
    clean_mask = (
        (~laps['PitInThisLap']) &
        (~laps['PitOutThisLap']) &
        (laps.get('IsAccurate',
                   pd.Series(True, index=laps.index)).fillna(True)) &
        (~laps.get('Deleted',
                    pd.Series(False, index=laps.index)).fillna(False)) &
        (laps['TrackStatus'].astype(str).isin(['1', '2'])) &
        (laps['LapTime_sec'].notna()) &
        (laps['LapTime_sec'] < race_median * 1.15) &
        (laps['LapTime_sec'] > race_median * 0.85) &
        # Exclude laps deeply in dirty air;
        # retain 999.0 (leader / gap unknown = free air)
        ((laps['GapToAhead_sec'] >= DIRTY_AIR_THRESHOLD) |
         (laps['GapToAhead_sec'] == 999.0))
    )
    clean = laps[clean_mask].copy()

    # For the regression, recode 999.0 as 0.0:
    # A gap of 999 means free air — no dirty air penalty, so the
    # marginal effect of gap at that distance is effectively zero.
    # Using 0.0 as the reference makes α₄ interpretable as the
    # penalty per second of gap reduction from free air.
    clean['GapForReg'] = clean['GapToAhead_sec'].replace(999.0, 0.0)

    compound_params = {}

    for compound in clean['Compound'].unique():
        sub = clean[clean['Compound'] == compound].copy()
        if len(sub) < MIN_DEG_SAMPLE:
            continue

        ages = sub['TyreLife'].dropna().values
        if len(ages) < MIN_DEG_SAMPLE:
            continue

        age_min = max(3, int(np.percentile(ages, 5)) + 1)
        age_max = max(age_min + 3, int(np.percentile(ages, 90)) - 1)

        best_k, best_r2 = age_min, -999.0

        for k in range(age_min, age_max + 1):
            sub_k = sub.copy()
            sub_k['phase1'] = np.minimum(sub_k['TyreLife'], k)
            sub_k['phase2'] = np.maximum(0.0, sub_k['TyreLife'] - k)
            X = sm.add_constant(
                sub_k[['phase1', 'phase2', 'FuelLoad_kg', 'GapForReg']]
            )
            fin = np.isfinite(X.values).all(axis=1) & \
                  np.isfinite(sub_k['LapTime_sec'].values)
            if fin.sum() < MIN_DEG_SAMPLE:
                continue
            try:
                m = sm.OLS(sub_k['LapTime_sec'][fin], X[fin]).fit(disp=0)
                if m.rsquared > best_r2:
                    best_r2 = m.rsquared
                    best_k  = k
            except Exception:
                continue

        # Final fit
        sub['phase1'] = np.minimum(sub['TyreLife'], best_k)
        sub['phase2'] = np.maximum(0.0, sub['TyreLife'] - best_k)
        X = sm.add_constant(sub[['phase1', 'phase2', 'FuelLoad_kg', 'GapForReg']])
        fin = np.isfinite(X.values).all(axis=1) & \
              np.isfinite(sub['LapTime_sec'].values)
        if fin.sum() < MIN_DEG_SAMPLE:
            continue
        try:
            m = sm.OLS(sub['LapTime_sec'][fin], X[fin]).fit(disp=0)
        except Exception as e:
            print(f"Final fit failed for {racename} {compound}: {e}")
            continue

        row = {
            'RaceName':              racename,
            'Season':                season,
            'Compound':              compound,
            'base_pace_sec':         float(m.params.get('const',      np.nan)),
            'deg_pre':               float(m.params.get('phase1',     0.0)),
            'deg_post':              float(m.params.get('phase2',     0.0)),
            'cliff_lap':             int(best_k),
            'fuel_coeff':            float(m.params.get('FuelLoad_kg', 0.035)),
            'gap_coeff':             float(m.params.get('GapForReg',  0.0)),
            'r_squared':             float(m.rsquared),
            'n_obs':                 int(fin.sum()),
            'tyre_params_available': (
                m.rsquared > 0.15 and fin.sum() >= MIN_DEG_SAMPLE
            ),
        }
        all_params.append(row)
        compound_params[compound] = row

    # Wet multipliers
    if 'INTERMEDIATE' in compound_params and 'WET' in compound_params:
        inter = compound_params['INTERMEDIATE']
        wet   = compound_params['WET']
        if (inter['tyre_params_available'] and wet['tyre_params_available']
                and inter['base_pace_sec'] > 0 and inter['deg_pre'] > 0):
            pace_mult = wet['base_pace_sec'] / inter['base_pace_sec']
            if 1.0 < pace_mult < 1.5:
                wet_multipliers.append({
                    'RaceName':            racename,
                    'pace_multiplier':     pace_mult,
                    'deg_pre_multiplier':  wet['deg_pre'] / inter['deg_pre'],
                    'deg_post_multiplier': (
                        wet['deg_post'] / inter['deg_post']
                        if inter['deg_post'] > 0 else 1.0
                    ),
                })

if not all_params:
    print("No tyre parameters could be estimated.")
    sys.exit(1)

params_df = pd.DataFrame(all_params)
params_df.to_csv(os.path.join(DATA_DIR, 'tyre_params.csv'), index=False)
n_unavail = (~params_df['tyre_params_available']).sum()
print(f"Saved tyre_params.csv: {len(params_df)} (race, compound) pairs. "
      f"Flagged unavailable: {n_unavail}.")

if len(wet_multipliers) >= MIN_WET_RACES:
    wm_df  = pd.DataFrame(wet_multipliers)
    pooled = {
        'wet_pace_multiplier':     float(wm_df['pace_multiplier'].mean()),
        'wet_deg_pre_multiplier':  float(wm_df['deg_pre_multiplier'].mean()),
        'wet_deg_post_multiplier': float(wm_df['deg_post_multiplier'].mean()),
        'n_races': len(wm_df),
    }
    print(f"Empirical wet multipliers from {len(wm_df)} races: {pooled}")
else:
    pooled = {
        'wet_pace_multiplier': 1.08, 'wet_deg_pre_multiplier': 1.20,
        'wet_deg_post_multiplier': 1.20, 'n_races': len(wet_multipliers),
    }
    print(f"Insufficient wet data ({len(wet_multipliers)} races). "
          f"Using defaults.")

pd.DataFrame([pooled]).to_csv(
    os.path.join(DATA_DIR, 'wet_multipliers.csv'), index=False)
sys.exit(0)
