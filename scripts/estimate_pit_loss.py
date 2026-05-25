"""
scripts/estimate_pit_loss.py

Estimates expected pit stop time loss per circuit, separately for normal
and Safety Car / VSC conditions.

Method:
  pit_loss = (inlap_time - ref_before) + (outlap_time - ref_after)

Circuit aliases (e.g. Brazilian/São Paulo, Mexican/Mexico City, Styrian/Austrian)
are normalised to a canonical name before aggregation so that all seasons at
the same physical track are pooled together.

Results are saved with BOTH the canonical name AND all known aliases so that
downstream scripts can join on any RaceName variant.
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR
from scripts.track_aliases import normalise, TRACK_ALIASES

SC_STATUSES = {'4', '6'}

def first_char_status(status):
    s = str(status).strip().replace('.0', '')
    return s[0] if s and s[0] != 'n' else '1'

observations = []   # one row per pit stop

lap_files = glob.glob(os.path.join(DATA_DIR, 'laps_*.csv'))
if not lap_files:
    print("No laps_*.csv files found.")
    sys.exit(1)

for f in lap_files:
    laps = pd.read_csv(f, low_memory=False)
    laps['LapTime_sec'] = pd.to_numeric(
        laps.get('LapTime_sec', pd.Series(dtype=float)), errors='coerce'
    )
    laps['PitInThisLap']  = laps['PitInTime'].notna()
    laps['PitOutThisLap'] = laps['PitOutTime'].notna()
    laps['TrackStatus_1'] = laps['TrackStatus'].apply(first_char_status)
    laps['IsSC'] = laps['TrackStatus_1'].isin(SC_STATUSES)

    racename  = laps['RaceName'].iloc[0]
    canonical = normalise(racename)
    race_median = laps['LapTime_sec'].median()
    if pd.isna(race_median) or race_median == 0:
        continue

    def is_clean(row):
        return (
            pd.notna(row['LapTime_sec']) and
            row['LapTime_sec'] > 0 and
            not row['PitInThisLap'] and
            not row['PitOutThisLap'] and
            row['TrackStatus_1'] not in {'5'} and
            row['LapTime_sec'] < race_median * 1.15 and
            row['LapTime_sec'] > race_median * 0.85
        )

    for driver, drv_laps in laps.groupby('Driver'):
        drv_laps = drv_laps.sort_values('LapNumber').reset_index(drop=True)

        for idx, row in drv_laps.iterrows():
            if not row['PitInThisLap']:
                continue
            if pd.isna(row['LapTime_sec']) or row['LapTime_sec'] <= 0:
                continue

            out_rows = drv_laps[
                (drv_laps.index > idx) & drv_laps['PitOutThisLap']
            ]
            if len(out_rows) == 0:
                continue
            out_idx = out_rows.index[0]
            out_row = drv_laps.loc[out_idx]
            if pd.isna(out_row['LapTime_sec']) or out_row['LapTime_sec'] <= 0:
                continue

            # Immediate clean neighbour before in-lap
            ref_before = None
            for _, br in drv_laps[drv_laps.index < idx].iloc[::-1].iterrows():
                if is_clean(br):
                    ref_before = br
                    break
            if ref_before is None:
                continue

            # Immediate clean neighbour after out-lap
            ref_after = None
            for _, ar in drv_laps[drv_laps.index > out_idx].iterrows():
                if is_clean(ar):
                    ref_after = ar
                    break
            if ref_after is None:
                continue

            under_sc = bool(row['IsSC'])
            pit_loss = (
                (row['LapTime_sec']     - ref_before['LapTime_sec']) +
                (out_row['LapTime_sec'] - ref_after['LapTime_sec'])
            )

            lo, hi = (2, 30) if under_sc else (5, 50)
            if not (lo < pit_loss < hi):
                continue

            observations.append({
                'CanonicalName': canonical,
                'pit_loss':      float(pit_loss),
                'under_sc':      under_sc,
            })

if not observations:
    print("No pit loss observations computed.")
    sys.exit(1)

df = pd.DataFrame(observations)

# Aggregate per canonical track name
agg = (df.groupby(['CanonicalName', 'under_sc'])['pit_loss']
         .agg(['median', 'std', 'count'])
         .reset_index()
         .rename(columns={'median': 'pit_loss_sec',
                          'std':    'pit_loss_std',
                          'count':  'n_stops'}))

normal = agg[~agg['under_sc']].drop(columns='under_sc').copy()
sc     = agg[ agg['under_sc']].drop(columns='under_sc').copy()
sc     = sc.rename(columns={'pit_loss_sec': 'pit_loss_sec_sc',
                             'pit_loss_std': 'pit_loss_std_sc',
                             'n_stops':      'n_stops_sc'})

canonical_df = normal.merge(sc, on='CanonicalName', how='left')

global_sc_median = float(df[df['under_sc']]['pit_loss'].median()) \
    if df['under_sc'].any() else 10.0
canonical_df['pit_loss_sec_sc'] = canonical_df['pit_loss_sec_sc'].fillna(global_sc_median)
canonical_df['n_stops_sc']      = canonical_df['n_stops_sc'].fillna(0).astype(int)

# Expand: create one row per RaceName alias so downstream joins work
all_race_names = set()
for f in lap_files:
    try:
        rn = pd.read_csv(f, usecols=['RaceName'], nrows=1)['RaceName'].iloc[0]
        all_race_names.add(rn)
    except Exception:
        pass

rows_out = []
for race_name in all_race_names:
    canonical = normalise(race_name)
    match = canonical_df[canonical_df['CanonicalName'] == canonical]
    if len(match) == 0:
        continue
    row = match.iloc[0].to_dict()
    row['RaceName'] = race_name
    rows_out.append(row)

out = pd.DataFrame(rows_out).drop(columns=['CanonicalName'])
out_path = os.path.join(DATA_DIR, 'pit_loss.csv')
out.to_csv(out_path, index=False)

print(f"Saved {out_path}: {len(out)} RaceName entries "
      f"({canonical_df['CanonicalName'].nunique()} unique circuits).")
print(f"Global SC fallback: {global_sc_median:.2f}s")
print(f"\nCanonical circuit summary:")
print(canonical_df[['CanonicalName','pit_loss_sec','n_stops',
                     'pit_loss_sec_sc','n_stops_sc']].to_string(index=False))
sys.exit(0)
