"""
calibration/fix_block_timelines.py

Resimulates ONLY the `block` timeline for every BLOCK decision point,
using the new apply_block_init mechanics, and overwrites those rows in
calibration/counterfactual_timelines.csv. The `pitted` timeline is left
untouched (it was already correct under the new init logic, since the
pitted branch only pits d2 — but see --also-pitted to refresh it too).

A backup is written before any change.

Run:
    python calibration/fix_block_timelines.py
    python calibration/fix_block_timelines.py --also-pitted
"""
import sys, os, shutil, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import simulate_counterfactual as sim

CAL_DIR  = os.path.dirname(os.path.abspath(__file__))
CF_PATH  = os.path.join(CAL_DIR, 'counterfactual_timelines.csv')
DP_PATH  = os.path.join(CAL_DIR, 'decision_points.csv')
BAK_PATH = CF_PATH + '.pre_block_timeline_fix.bak'


def read_csv_any(path):
    try:
        return pd.read_csv(path, encoding='utf-8')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='cp1252')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blocked-only', action='store_true',
                    help='Resimulate only the block timeline, not pitted '
                         '(default: resimulate both, since the entire BLOCK '
                         'model changed and both timelines are stale)')
    args = ap.parse_args()

    if not os.path.exists(BAK_PATH):
        shutil.copy2(CF_PATH, BAK_PATH)
        print(f"Backup written: {BAK_PATH}")
    else:
        print(f"Backup exists: {BAK_PATH} (not overwritten)")

    cf = read_csv_any(CF_PATH)
    dp = read_csv_any(DP_PATH)
    print(f"Loaded {len(cf)} timeline rows, {len(dp)} decision points")
    print(f"BLOCK_D2_PITTED_MODE = {sim.BLOCK_D2_PITTED_MODE}")

    # Which internal branches to resimulate. The whole BLOCK simulation
    # model changed (apply_block_init + tyrecap), so by default BOTH the
    # block and pitted timelines are regenerated.
    want = ['blocked'] if args.blocked_only else ['blocked', 'observed']

    original_get_branches = sim.get_branches
    def block_branches_only(dp_type):
        if dp_type == 'BLOCK':
            return want
        return original_get_branches(dp_type)
    sim.get_branches = block_branches_only

    block_dps = dp[dp['Type'] == 'BLOCK'].copy()
    print(f"Resimulating {want} for {len(block_dps)} BLOCK decision points...")

    new_rows = []
    for idx, dp_row in block_dps.iterrows():
        dp_row      = dp_row.copy()
        dp_row.name = idx
        try:
            new_rows.extend(sim.process_dp(dp_row, n_runs=sim.N_RUNS_DEFAULT))
        except Exception as e:
            print(f"  ERROR {dp_row.get('RaceName','?')} "
                  f"lap {dp_row.get('Lap','?')}: {e}")

    sim.get_branches = original_get_branches

    new_df = pd.DataFrame(new_rows)
    print(f"Resimulated {len(new_df)} rows  "
          f"(timelines: {sorted(new_df['Timeline'].unique())})")

    # Drop stale BLOCK rows for the timelines we just regenerated, append fresh
    new_timeline_vals = set(new_df['Timeline'].unique())
    is_stale = ((cf['Type'] == 'BLOCK') &
                (cf['Timeline'].isin(new_timeline_vals)))
    print(f"Dropping {is_stale.sum()} stale BLOCK rows, "
          f"appending {len(new_df)} fresh")
    cf_kept = cf[~is_stale].copy()

    for c in cf_kept.columns:
        if c not in new_df.columns:
            new_df[c] = np.nan
    new_df = new_df[cf_kept.columns]

    out = pd.concat([cf_kept, new_df], ignore_index=True)
    out = out.sort_values(
        ['Season', 'Round', 'DecisionLap', 'Type', 'Team', 'Timeline'],
        kind='stable').reset_index(drop=True)
    out.to_csv(CF_PATH, index=False, encoding='utf-8')
    print(f"\nWritten: {CF_PATH}  ({len(out)} rows)")

    # Sanity check — Abu Dhabi 2021
    s = out[(out['Season'] == 2021) & (out['Round'] == 22) &
            (out['Type'] == 'BLOCK')]
    if not s.empty:
        print("\nAbu Dhabi 2021 BLOCK rows:")
        cols = ['Timeline', 'FinalPos_d2', 'FinalPos_d1own',
                'FinalPos_d1opp', 'DeltaConstructors', 'DeltaDrivers']
        cols = [c for c in cols if c in s.columns]
        print(s[cols].to_string(index=False))


if __name__ == '__main__':
    main()