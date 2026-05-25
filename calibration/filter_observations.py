"""
calibration/filter_observations.py

Filters master_laps.csv to calibration-eligible observations.
Reads in chunks to avoid out-of-memory errors.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from config import DATA_DIR, VALID_STRATEGY_STATUSES

in_path  = os.path.join(DATA_DIR, 'master_laps.csv')
out_path = os.path.join(DATA_DIR, 'target_observations.csv')

CHUNK_SIZE = 100_000

def to_bool(series):
    """Robustly convert any mix of bool/int/float/string to bool."""
    return (series.astype(str).str.strip().str.lower()
            .isin({'true', '1', '1.0', 'yes'}))

header_written = False
total_kept = 0
total_read = 0

for chunk in pd.read_csv(in_path, chunksize=CHUNK_SIZE, low_memory=False):
    total_read += len(chunk)

    is_target      = to_bool(chunk.get('IsTargetTeam',
                              pd.Series(['false']*len(chunk), index=chunk.index)))
    pit_out        = to_bool(chunk.get('PitOutThisLap',
                              pd.Series(['false']*len(chunk), index=chunk.index)))
    pit_in         = to_bool(chunk.get('PitInThisLap',
                              pd.Series(['false']*len(chunk), index=chunk.index)))
    tyre_available = to_bool(chunk.get('tyre_params_available',
                              pd.Series(['false']*len(chunk), index=chunk.index)))

    # TrackStatus: take first character, match against valid set
    # Valid: 1=green, 2=yellow, 4=SC, 6=VSC
    track_status_clean = (
        chunk['TrackStatus']
        .astype(str).str.strip()
        .str.replace(r'\.0$', '', regex=True)
        .str[0]
        .replace({'n': '1'})   # 'nan' -> green
    )
    track_ok = track_status_clean.isin(VALID_STRATEGY_STATUSES)

    mask     = is_target & ~pit_out & ~pit_in & tyre_available & track_ok
    filtered = chunk[mask]

    # Deduplicate: same driver, same lap, same race should appear once
    if len(filtered) > 0:
        filtered = filtered.drop_duplicates(
            subset=['Season', 'Round', 'Driver', 'LapNumber']
        )

    if len(filtered) > 0:
        filtered.to_csv(out_path,
                        mode='w' if not header_written else 'a',
                        header=not header_written,
                        index=False)
        header_written = True
        total_kept += len(filtered)

if not header_written:
    pd.DataFrame().to_csv(out_path, index=False)

print(f"Read {total_read} rows, kept {total_kept} target observations.")
print(f"Saved {out_path}")

if total_kept == 0:
    print("WARNING: zero observations kept. Diagnosing...")
    sample = pd.read_csv(in_path, nrows=5000, low_memory=False)
    for col in ['IsTargetTeam', 'PitOutThisLap', 'PitInThisLap',
                'tyre_params_available', 'TrackStatus']:
        if col in sample.columns:
            print(f"  {col} unique values: {sample[col].unique()[:10]}")
    sys.exit(1)

sys.exit(0)
