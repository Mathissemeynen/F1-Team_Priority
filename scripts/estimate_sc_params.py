"""
scripts/estimate_sc_params.py

Estimates SC and VSC probability per circuit, pooled across all seasons.
Uses track alias normalisation so aliases (Styrian/Austrian, Brazilian/São Paulo etc.)
are aggregated together before computing probabilities.
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR, TRACK_STATUS_SC, TRACK_STATUS_VSC
from scripts.track_aliases import normalise

def first_char_status(status):
    s = str(status).strip().replace('.0', '')
    return s[0] if s and s[0] != 'n' else '1'

lap_files = glob.glob(os.path.join(DATA_DIR, 'laps_*.csv'))
if not lap_files:
    print("No laps_*.csv files found.")
    sys.exit(1)

# Accumulate lap counts and SC/VSC counts per canonical circuit
circuit_counts = {}   # canonical -> {'total': int, 'sc': int, 'vsc': int}
sc_periods_all = []

for f in lap_files:
    laps = pd.read_csv(f, low_memory=False)
    if 'TrackStatus' not in laps.columns:
        continue

    racename  = laps['RaceName'].iloc[0]
    canonical = normalise(racename)

    def safe_mode(x):
        m = x.mode()
        return str(m.iloc[0]) if len(m) > 0 else '1'

    lap_status = (
        laps.groupby('LapNumber')['TrackStatus']
        .agg(safe_mode)
        .reset_index()
    )
    lap_status.columns = ['LapNumber', 'TrackStatus']
    lap_status['ts1'] = lap_status['TrackStatus'].apply(first_char_status)
    lap_status['is_sc']  = lap_status['ts1'] == TRACK_STATUS_SC
    lap_status['is_vsc'] = lap_status['ts1'] == TRACK_STATUS_VSC

    n_total = len(lap_status)
    n_sc    = int(lap_status['is_sc'].sum())
    n_vsc   = int(lap_status['is_vsc'].sum())

    if canonical not in circuit_counts:
        circuit_counts[canonical] = {'total': 0, 'sc': 0, 'vsc': 0}
    circuit_counts[canonical]['total'] += n_total
    circuit_counts[canonical]['sc']    += n_sc
    circuit_counts[canonical]['vsc']   += n_vsc

    # SC period lengths
    in_sc, period_len = False, 0
    for _, r in lap_status.iterrows():
        if r['is_sc']:
            in_sc = True
            period_len += 1
        elif in_sc:
            sc_periods_all.append({'CanonicalName': canonical,
                                   'sc_length_laps': period_len})
            in_sc = False
            period_len = 0
    if in_sc:
        sc_periods_all.append({'CanonicalName': canonical,
                               'sc_length_laps': period_len})

# Build canonical stats
canonical_stats = []
for canonical, counts in circuit_counts.items():
    n = counts['total']
    canonical_stats.append({
        'CanonicalName': canonical,
        'sc_prob':  counts['sc']  / n if n > 0 else 0.0,
        'vsc_prob': counts['vsc'] / n if n > 0 else 0.0,
        'n_laps_total': n,
    })

canonical_df = pd.DataFrame(canonical_stats)

# Expand to all RaceNames seen in data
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
out.to_csv(os.path.join(DATA_DIR, 'sc_prob.csv'), index=False)

# SC duration distribution
sc_periods_df = pd.DataFrame(sc_periods_all) if sc_periods_all else pd.DataFrame(
    columns=['CanonicalName', 'sc_length_laps'])
sc_periods_df.to_csv(os.path.join(DATA_DIR, 'sc_periods.csv'), index=False)

if len(sc_periods_df) > 0:
    mean_dur = sc_periods_df['sc_length_laps'].mean()
    sc_rate  = 1.0 / mean_dur
else:
    mean_dur, sc_rate = 5.0, 0.20

print(f"Saved sc_prob.csv: {len(out)} RaceName entries.")
print(f"Mean SC duration: {mean_dur:.1f} laps | Lambda: {sc_rate:.4f}")
print(f"Add to config.py: SC_DURATION_RATE = {sc_rate:.4f}")
print(f"\nCanonical circuit SC probabilities (top 10 by sc_prob):")
print(canonical_df.sort_values('sc_prob', ascending=False).head(10).to_string(index=False))
sys.exit(0)
