"""
scripts/collect_laps.py

Gap computation via LapStartTime differences.

LapStartTime is the absolute session timestamp at which each driver crossed
the start/finish line to begin that lap. The gap between driver A (ahead) and
driver B (behind) at lap N is simply:

  gap = LapStartTime(B, N) - LapStartTime(A, N)

This is a direct measurement with no cumulative drift — every lap is
independent. It requires no imputation and is available for all seasons.

Lapped cars are detected when the implied gap exceeds one full median lap
time, or when the position ordering is inconsistent with the time ordering.
Those gaps are set to 999.0.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import fastf1
import pandas as pd
import numpy as np
from tqdm import tqdm
from fastf1.req import RateLimitExceededError
from config import CACHE_DIR, DATA_DIR, API_DELAY_SECONDS, Q2_TYRE_RULE_LAST_SEASON

fastf1.Cache.enable_cache(CACHE_DIR)
pairs = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))


def compute_gaps_from_lapstarttime(laps: pd.DataFrame) -> tuple:
    """
    Compute GapToAhead_sec and GapConsistent using LapStartTime.

    LapStartTime is an absolute session timestamp. For two cars on the same
    lap, the difference in their LapStartTime values equals the gap between
    them on track at the start/finish line.

    Returns (GapToAhead_sec Series, GapConsistent Series).
    """
    # Convert LapStartTime to total seconds from session start
    if 'LapStartTime' not in laps.columns:
        return (pd.Series(999.0, index=laps.index),
                pd.Series(True,  index=laps.index))

    laps = laps.copy()
    laps['LapStart_s'] = pd.to_timedelta(
        laps['LapStartTime'], errors='coerce'
    ).dt.total_seconds()

    gap_out        = pd.Series(999.0, index=laps.index)
    consistent_out = pd.Series(True,  index=laps.index)
    n_inconsistent = 0

    race_median_lt = laps['LapTime_sec'].median()
    if pd.isna(race_median_lt):
        race_median_lt = 90.0

    for lap_num, grp in laps.groupby('LapNumber'):
        valid = grp.dropna(subset=['LapStart_s', 'Position'])
        if len(valid) < 2:
            continue

        # Sort by LapStartTime — earlier time = further ahead on track
        time_sorted = valid.sort_values('LapStart_s')
        pos_sorted  = valid.sort_values('Position')

        # Build position -> LapStart_s lookup
        start_by_driver = valid.set_index('Driver')['LapStart_s']
        pos_by_driver   = valid.set_index('Driver')['Position']

        for idx, row in valid.iterrows():
            driver = row['Driver']
            pos    = int(row['Position'])

            if pos == 1:
                gap_out[idx] = 999.0
                continue

            # Find the driver ahead according to FastF1 position
            ahead_rows = valid[valid['Position'] == pos - 1]
            if len(ahead_rows) == 0:
                gap_out[idx] = 999.0
                continue

            driver_ahead = ahead_rows.iloc[0]['Driver']
            t_this  = start_by_driver.get(driver, np.nan)
            t_ahead = start_by_driver.get(driver_ahead, np.nan)

            if pd.isna(t_this) or pd.isna(t_ahead):
                gap_out[idx] = 999.0
                continue

            raw_gap = t_this - t_ahead

            # Negative gap: timing anomaly or lapped situation
            if raw_gap < 0:
                gap_out[idx] = 999.0
                continue

            # Gap > one full lap: lapped car
            if raw_gap >= race_median_lt:
                gap_out[idx] = 999.0
                continue

            # Consistency check: the time ordering should match position ordering
            # Find this driver's rank in the time-sorted list
            time_rank = (time_sorted['Driver'].tolist().index(driver)
                         + 1 if driver in time_sorted['Driver'].values else pos)
            if abs(time_rank - pos) > 1:
                gap_out[idx]        = 999.0
                consistent_out[idx] = False
                n_inconsistent     += 1
                continue

            gap_out[idx] = float(raw_gap)

    if n_inconsistent > 0:
        pct = 100 * n_inconsistent / max(len(laps), 1)
        print(f"    Inconsistent gaps: {n_inconsistent} ({pct:.1f}%) -> 999.0")

    return gap_out, consistent_out


for _, race in tqdm(pairs.iterrows(), total=len(pairs), desc='Collecting laps'):
    year = int(race['Season'])
    rnd  = int(race['Round'])

    outfile = os.path.join(DATA_DIR, f'laps_{year}_{rnd:02d}.csv')
    if os.path.exists(outfile):
        continue

    try:
        session = fastf1.get_session(year, rnd, 'R')
        session.load(telemetry=False, weather=True, messages=True)

        laps = session.laps.copy()

        # LapTime in seconds
        laps['LapTime_sec'] = laps['LapTime'].dt.total_seconds()

        # Pit flags and next-stint compound
        laps['PitInThisLap']  = laps['PitInTime'].notna()
        laps['PitOutThisLap'] = laps['PitOutTime'].notna()
        laps = laps.sort_values(['Driver', 'LapNumber'])
        laps['CompoundNextStint'] = laps.groupby('Driver')['Compound'].shift(-1)
        laps.loc[~laps['PitInThisLap'], 'CompoundNextStint'] = np.nan

        # Rainfall
        weather = session.weather_data[['Time', 'Rainfall']].copy()
        weather['Time_s'] = weather['Time'].dt.total_seconds()
        laps['LapStart_s_tmp'] = laps['LapStartTime'].dt.total_seconds()
        laps = pd.merge_asof(
            laps.sort_values('LapStart_s_tmp'),
            weather.sort_values('Time_s'),
            left_on='LapStart_s_tmp', right_on='Time_s',
            direction='backward'
        )
        laps['Rainfall'] = laps['Rainfall'].fillna(False).astype(bool)
        laps = laps.drop(columns=['LapStart_s_tmp'], errors='ignore')

        # Gap computation via LapStartTime
        laps['GapToAhead_sec'], laps['GapConsistent'] = \
            compute_gaps_from_lapstarttime(laps)

        # Race metadata
        laps['Season']      = year
        laps['Round']       = rnd
        laps['RaceName']    = race['RaceName']
        laps['TeamA']       = race['TeamA']
        laps['TeamB']       = race['TeamB']
        laps['LeadDriverA'] = race['LeadDriverA']
        laps['LeadDriverB'] = race['LeadDriverB']

        # Q2 tyre rule
        if year <= Q2_TYRE_RULE_LAST_SEASON:
            try:
                q_session = fastf1.get_session(year, rnd, 'Q')
                q_session.load(telemetry=False, weather=False, messages=False)
                top10 = set(
                    q_session.results[
                        q_session.results['Position'] <= 10
                    ]['Abbreviation'].tolist()
                )
                laps['StartsOnQ2Tyre'] = (
                    laps['Driver'].isin(top10) & (laps['LapNumber'] == 1)
                )
                time.sleep(API_DELAY_SECONDS)
            except RateLimitExceededError as e:
                print(f"\nRate limit loading Q for {year} R{rnd}: {e}")
                laps['StartsOnQ2Tyre'] = False
                laps.to_csv(outfile, index=False)
                sys.exit(2)
            except Exception as e:
                print(f"\nCould not load Q for {year} R{rnd}: {e}")
                laps['StartsOnQ2Tyre'] = False
        else:
            laps['StartsOnQ2Tyre'] = False

        laps['RedFlagLap'] = laps['TrackStatus'].astype(str) == '5'

        # Summary
        n_total  = len(laps)
        n_valid  = (laps['GapToAhead_sec'] < 999.0).sum()
        n_leader = (laps['Position'] == 1).sum()
        non_lead = max(n_total - n_leader, 1)
        print(f"  {year} R{rnd}: {n_total} laps | "
              f"valid gaps {n_valid}/{non_lead} ({100*n_valid/non_lead:.0f}%)")

        laps.to_csv(outfile, index=False)

    except RateLimitExceededError as e:
        print(f"\nRate limit at {year} R{rnd}: {e}")
        sys.exit(2)
    except Exception as e:
        print(f"\nERROR {year} R{rnd}: {e}")
        import traceback; traceback.print_exc()

    time.sleep(API_DELAY_SECONDS)

print("Done collecting laps.")

"""
cleaning pass .
"""
import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from tqdm import tqdm
from config import DATA_DIR

def to_bool_series(s):
    return s.astype(str).str.strip().str.lower().isin({'true', '1', '1.0', 'yes'})

def is_missing(val):
    """True if val is NaN, None, or empty string."""
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == '':
        return True
    return False

lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
if not lap_files:
    print("No laps_*.csv files found.")
    sys.exit(1)

print(f"Cleaning {len(lap_files)} lap files...")

total_tyre = 0
total_compound = 0
total_pos = 0
total_next = 0

for f in tqdm(lap_files, desc="Cleaning"):
    laps = pd.read_csv(f, low_memory=False)
    changed = False

    # Ensure bool columns are proper bools
    for col in ['PitInThisLap', 'PitOutThisLap']:
        if col in laps.columns:
            laps[col] = to_bool_series(laps[col])

    # Numeric coercion
    laps['TyreLife']  = pd.to_numeric(laps.get('TyreLife',  pd.Series(dtype=float)), errors='coerce')
    laps['LapNumber'] = pd.to_numeric(laps['LapNumber'], errors='coerce')
    laps['Position']  = pd.to_numeric(laps.get('Position', pd.Series(dtype=float)), errors='coerce')

    # TrackStatus: normalise to first character
    if 'TrackStatus' in laps.columns:
        def norm_ts(s):
            s = str(s).strip().replace('.0', '')
            return '1' if s in ('nan', 'NaN', '') else s[0]
        laps['TrackStatus'] = laps['TrackStatus'].apply(norm_ts)

    # Replace empty string Compound with NaN so is_missing() catches it
    if 'Compound' in laps.columns:
        laps['Compound'] = laps['Compound'].replace('', np.nan)

    for driver, didx in laps.groupby('Driver').groups.items():
        drv = laps.loc[didx].sort_values('LapNumber')
        drv_indices = drv.index.tolist()

        # ── Fix 2: Position missing ──────────────────────────────────────────
        # Rules:
        #   - Lap 1 missing (pit lane start / timing gap): use lap 2 position
        #   - Driver retired on this lap: encode as 30 (DNF sentinel)
        #   - In-lap with missing position: use previous lap's position
        #   - Any other missing: use next lap's position
        #
        # Retirement detection: driver has no more laps after this one
        # (or the last lap in their data has no position either)
        max_lap = max(laps.at[i2, 'LapNumber'] for i2 in drv_indices)

        for i, idx in enumerate(drv_indices):
            pos_val = laps.at[idx, 'Position']
            if pd.notna(pos_val) and str(pos_val).strip() not in ('', 'nan'):
                continue

            lap_n  = laps.at[idx, 'LapNumber']
            is_pit_in  = bool(laps.at[idx, 'PitInThisLap'])
            is_last_lap = (lap_n == max_lap)

            # Check if this is effectively a retirement lap:
            # last lap for this driver AND no valid position on the lap after
            is_dnf = False
            if is_last_lap:
                # No more laps — likely retired or classified without timing
                is_dnf = True
            elif i < len(drv_indices) - 1:
                next_idx = drv_indices[i + 1]
                next_pos = laps.at[next_idx, 'Position']
                # If the next lap also has no position and there's a big
                # lap gap, it's a retirement
                next_lap_n = laps.at[next_idx, 'LapNumber']
                if pd.isna(next_pos) and (next_lap_n - lap_n) > 2:
                    is_dnf = True

            if is_dnf:
                laps.at[idx, 'Position'] = 30  # DNF sentinel
                total_pos += 1
                changed = True
                continue

            # Not a retirement — impute from neighbour
            if is_pit_in:
                # In-lap: use previous lap's position
                if i > 0:
                    ref_idx = drv_indices[i - 1]
                    ref_pos = laps.at[ref_idx, 'Position']
                    if pd.notna(ref_pos):
                        laps.at[idx, 'Position'] = ref_pos
                        total_pos += 1
                        changed = True
            else:
                # All other cases (lap 1, mid-race gap): use next lap
                if i < len(drv_indices) - 1:
                    ref_idx = drv_indices[i + 1]
                    ref_pos = laps.at[ref_idx, 'Position']
                    if pd.notna(ref_pos):
                        laps.at[idx, 'Position'] = ref_pos
                        total_pos += 1
                        changed = True

        # ── Fix 1: TyreLife and Compound missing ─────────────────────────────
        for i, idx in enumerate(drv_indices):
            tyre_missing     = pd.isna(laps.at[idx, 'TyreLife'])
            compound_missing = is_missing(laps.at[idx, 'Compound'])

            if not tyre_missing and not compound_missing:
                continue

            lap_n    = int(laps.at[idx, 'LapNumber'])
            compound = laps.at[idx, 'Compound']  # may be NaN

            # Scan forward: find next lap with valid TyreLife
            # Stop at PitOut (new stint)
            ref_found = False
            for j in range(i + 1, len(drv_indices)):
                ref_idx = drv_indices[j]
                if laps.at[ref_idx, 'PitOutThisLap']:
                    break  # new stint
                ref_tl  = laps.at[ref_idx, 'TyreLife']
                ref_cmp = laps.at[ref_idx, 'Compound']
                ref_lap = int(laps.at[ref_idx, 'LapNumber'])

                if pd.isna(ref_tl) or is_missing(ref_cmp):
                    continue

                # If our compound is known, must match; if unknown, accept any
                if not compound_missing and ref_cmp != compound:
                    continue

                imputed_tl  = max(0.0, float(ref_tl) - (ref_lap - lap_n))
                if tyre_missing:
                    laps.at[idx, 'TyreLife'] = imputed_tl
                    total_tyre += 1
                    changed = True
                if compound_missing:
                    laps.at[idx, 'Compound'] = ref_cmp
                    total_compound += 1
                    changed = True
                ref_found = True
                break

            if ref_found:
                continue

            # Scan backward: stop at PitIn
            for j in range(i - 1, -1, -1):
                ref_idx = drv_indices[j]
                if laps.at[ref_idx, 'PitInThisLap']:
                    break  # pit entry — different stint
                ref_tl  = laps.at[ref_idx, 'TyreLife']
                ref_cmp = laps.at[ref_idx, 'Compound']
                ref_lap = int(laps.at[ref_idx, 'LapNumber'])

                if pd.isna(ref_tl) or is_missing(ref_cmp):
                    continue

                if not compound_missing and ref_cmp != compound:
                    continue

                imputed_tl = float(ref_tl) + (lap_n - ref_lap)
                if tyre_missing:
                    laps.at[idx, 'TyreLife'] = imputed_tl
                    total_tyre += 1
                    changed = True
                if compound_missing:
                    laps.at[idx, 'Compound'] = ref_cmp
                    total_compound += 1
                    changed = True
                break

        # ── Fix 3: CompoundNextStint missing on pit-in laps ──────────────────
        if 'CompoundNextStint' not in laps.columns:
            laps['CompoundNextStint'] = np.nan

        for i, idx in enumerate(drv_indices):
            if not laps.at[idx, 'PitInThisLap']:
                continue
            if not is_missing(laps.at[idx, 'CompoundNextStint']):
                continue

            pit_lap_n = int(laps.at[idx, 'LapNumber'])
            # Find the next lap and read its compound
            for j in range(i + 1, len(drv_indices)):
                ref_idx     = drv_indices[j]
                next_compound = laps.at[ref_idx, 'Compound']
                if not is_missing(next_compound):
                    laps.at[idx, 'CompoundNextStint'] = next_compound
                    total_next += 1
                    changed = True
                    break

    if changed:
        laps.to_csv(f, index=False)

print(f"\nCleaning complete.")
print(f"  TyreLife values imputed:       {total_tyre}")
print(f"  Compound values imputed:       {total_compound}")
print(f"  Position values imputed:       {total_pos}")
print(f"  CompoundNextStint filled:      {total_next}")
sys.exit(0)
