"""
calibration/find_istp_v4.py

Sweeps TP from 0.00 to 1.00 in steps of 0.01.
At each TP, computes Z = TP * DC + (1-TP) * DD for every branch of every
decision point, assigns that TP value to ALL branches tied for the highest Z.

After the sweep each branch has a list of TP values where it was optimal.
The "observed" branch is identified per Type:
  - TEAM_ORDERS : branch label == ObservedAction (hold_station/let_by/let_them_race)
  - all others  : branch label == 'observed'

Output columns per (decision_point x branch):
  Season, Round, RaceName, Team, SecondDriver, LeadDriverOwn, LeadDriverOpp,
  DecisionLap, Type, ObservedAction, Timeline, IsObserved,
  DC, DD,
  TP_low, TP_high, TP_width,
  HasISTP, ISTP_low, ISTP_high
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from config import DATA_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────
IN_PATH  = os.path.join(os.path.dirname(__file__), 'counterfactual_timelines.csv')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'istp_results_v4.csv')

# ── TP grid ───────────────────────────────────────────────────────────────────
TP_VALS = np.round(np.arange(0.00, 1.01, 0.01), 2)   # 101 values

# ── Noise tolerance for ties ─────────────────────────────────────────────────
# Two branches with Z values within TIE_EPSILON of the max are treated as
# tied at that TP. This prevents Monte Carlo noise from arbitrarily denying
# an ISTP to the observed branch when a counterfactual is fractionally
# "better" but not meaningfully so.
# Default 0.3 ≈ 1 standard error of the mean of DeltaConstructors/Drivers
# at N=50 runs given typical per-run std of 1.5-2 points.
TIE_EPSILON_DEFAULT = 0.3
TIE_EPSILON = TIE_EPSILON_DEFAULT   # mutable global, set by main()

# ── Output columns ────────────────────────────────────────────────────────────
OUT_COLS = [
    'Season', 'Round', 'RaceName', 'Team', 'SecondDriver',
    'LeadDriverOwn', 'LeadDriverOpp', 'DecisionLap', 'Type', 'ObservedAction',
    'Timeline', 'IsObserved',
    'DC', 'DD',
    'TP_low', 'TP_high', 'TP_width',
    'HasISTP', 'ISTP_low', 'ISTP_high',
]

# ── DP identity columns (group key) ──────────────────────────────────────────
DP_KEY = [
    'Season', 'Round', 'RaceName', 'Team', 'SecondDriver',
    'LeadDriverOwn', 'LeadDriverOpp', 'DecisionLap', 'Type', 'ObservedAction',
]


def observed_branch_label(dp_type, observed_action):
    """
    Maps (dp_type, observed_action) to the Timeline value that represents
    what the team actually did. Timeline values use the clear naming
    convention written by simulate_counterfactual.py.
    """
    if dp_type == 'TEAM_ORDERS':
        # hold_station / let_by / let_them_race map directly
        return str(observed_action)

    mapping = {
        'BLOCK': {
            'blocked'            : 'block',     # team blocked
            'pitted_before_catch': 'pitted',    # team pitted, no block
        },
        'EARLY_PIT': {
            'early_pit'   : 'pit_early',
            'pitted_early': 'pit_early',
            'stayed_out'  : 'stay_out',
        },
        'FASTEST_LAP': {
            'pitted_for_fl': 'pit_for_fastest_lap',
            'stayed_out'   : 'stay_out',
        },
        'SC_STAY_OUT': {
            'pitted'    : 'pit_under_sc',
            'stayed_out': 'stay_out',
        },
        'STRATEGY_SPLIT': {
            'same' : 'same',
            'split': 'same',   # 'same' is the observed-baseline branch;
                               # the two alternative_* branches are the cfs
        },
    }
    return mapping.get(dp_type, {}).get(str(observed_action), 'same'
                                        if dp_type == 'STRATEGY_SPLIT'
                                        else 'stay_out')


def sweep_dp(group_df):
    """
    Runs the TP sweep for one decision point (all its branches).
    Returns a list of result dicts, one per branch.
    """
    # Build branch arrays
    branches  = group_df['Timeline'].tolist()
    dc_vals   = group_df['DeltaConstructors'].values.astype(float)
    dd_vals   = group_df['DeltaDrivers'].values.astype(float)
    n_b       = len(branches)

    # observed branch label for this DP
    dp_type  = group_df['Type'].iloc[0]
    obs_act  = group_df['ObservedAction'].iloc[0]
    obs_lbl  = observed_branch_label(dp_type, obs_act)

    # TP sweep: for each TP, find which branch(es) maximise Z within ε.
    #
    # Why ε > 0:
    # Each DC/DD value is the mean of N=50 Monte Carlo runs with per-run
    # std on the order of 1-2 points → standard error of the mean ~0.2-0.3
    # points. Two branches whose Z values differ by less than this are
    # statistically indistinguishable. Treating them as tied avoids
    # arbitrarily excluding the observed branch when a counterfactual happens
    # to be 0.05 points "better" due to Monte Carlo noise.
    optimal_tps = [[] for _ in range(n_b)]

    for tp in TP_VALS:
        z = tp * dc_vals + (1 - tp) * dd_vals
        max_z   = z.max()
        winners = np.where(z >= max_z - TIE_EPSILON)[0]   # within ε of max
        for idx in winners:
            optimal_tps[idx].append(float(tp))

    # Build output rows
    rows = []
    for i, branch in enumerate(branches):
        tps = optimal_tps[i]
        is_obs = (branch == obs_lbl)

        if tps:
            tp_low   = float(min(tps))
            tp_high  = float(max(tps))
            tp_width = round(tp_high - tp_low, 2)
        else:
            tp_low = tp_high = tp_width = float('nan')

        has_istp  = is_obs and len(tps) > 0
        istp_low  = tp_low  if has_istp else float('nan')
        istp_high = tp_high if has_istp else float('nan')

        row = {c: group_df[c].iloc[0] for c in DP_KEY}
        row.update({
            'Timeline'   : branch,
            'IsObserved' : is_obs,
            'DC'         : dc_vals[i],
            'DD'         : dd_vals[i],
            'TP_low'     : tp_low,
            'TP_high'    : tp_high,
            'TP_width'   : tp_width,
            'HasISTP'    : has_istp,
            'ISTP_low'   : istp_low,
            'ISTP_high'  : istp_high,
        })
        rows.append(row)

    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--epsilon', type=float, default=TIE_EPSILON_DEFAULT,
                    help='Tie tolerance in points. A branch is considered '
                         'optimal at TP if its Z is within ε of max. '
                         f'Default {TIE_EPSILON_DEFAULT}.')
    args = ap.parse_args()
    global TIE_EPSILON
    TIE_EPSILON = args.epsilon
    print(f"Tie tolerance ε = {TIE_EPSILON} pts")

    print(f"Loading: {IN_PATH}")
    try:
        df = pd.read_csv(IN_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(IN_PATH, encoding='cp1252')

    print(f"  {len(df):,} rows, "
          f"{df[DP_KEY].drop_duplicates().shape[0]} decision points")

    # Sanity: check required columns exist
    for c in ['DeltaConstructors', 'DeltaDrivers', 'Timeline']:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    # Drop rows with NaN DC or DD (shouldn't happen but be safe)
    n_before = len(df)
    df = df.dropna(subset=['DeltaConstructors', 'DeltaDrivers'])
    if len(df) < n_before:
        print(f"  Dropped {n_before - len(df)} rows with NaN DC/DD")

    # Group by DP and sweep
    all_rows = []
    groups   = df.groupby(DP_KEY, sort=False)
    n_groups = len(groups)
    print(f"  Sweeping {n_groups} decision points...")

    n_no_istp  = 0
    n_has_istp = 0

    for i, (key, grp) in enumerate(groups):
        grp = grp.reset_index(drop=True)
        rows = sweep_dp(grp)
        all_rows.extend(rows)

        # Count ISTP outcomes
        for r in rows:
            if r['IsObserved']:
                if r['HasISTP']:
                    n_has_istp += 1
                else:
                    n_no_istp  += 1

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n_groups} done...")

    result = pd.DataFrame(all_rows)[OUT_COLS]

    # Sort by (Season, Round, DecisionLap, Type, Team, Timeline)
    result = result.sort_values(
        by=['Season', 'Round', 'DecisionLap', 'Type', 'Team', 'Timeline'],
        kind='stable').reset_index(drop=True)

    result.to_csv(OUT_PATH, index=False, encoding='utf-8')

    # ── Summary stats ─────────────────────────────────────────────────────────
    obs = result[result['IsObserved']]
    print(f"\nResults written to: {OUT_PATH}")
    print(f"  Total rows       : {len(result):,}")
    print(f"  Decision points  : {n_groups}")
    print(f"  Has ISTP         : {n_has_istp} ({100*n_has_istp/n_groups:.1f}%)")
    print(f"  No ISTP          : {n_no_istp} ({100*n_no_istp/n_groups:.1f}%)")

    print(f"\nISTP width distribution (observed branch only):")
    widths = obs['TP_width'].dropna()
    if len(widths):
        print(f"  mean  : {widths.mean():.3f}")
        print(f"  median: {widths.median():.3f}")
        print(f"  std   : {widths.std():.3f}")
        print(f"  min   : {widths.min():.3f}")
        print(f"  max   : {widths.max():.3f}")

    print(f"\nISTP range distribution (observed branch only, HasISTP=True):")
    istp_obs = obs[obs['HasISTP']]
    if len(istp_obs):
        print(f"  ISTP_low  mean : {istp_obs['ISTP_low'].mean():.3f}")
        print(f"  ISTP_high mean : {istp_obs['ISTP_high'].mean():.3f}")

    print(f"\nBy Type:")
    for t, sub in obs.groupby('Type'):
        n_total = len(sub)
        n_istp  = sub['HasISTP'].sum()
        w_mean  = sub['TP_width'].dropna().mean()
        print(f"  {t:15s}: {n_istp:3d}/{n_total:3d} have ISTP  "
              f"| mean width {w_mean:.3f}")


if __name__ == '__main__':
    main()