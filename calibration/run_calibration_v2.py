"""
calibration/run_calibration_v2.py

Orchestrates the full calibration pipeline:
  1. For each race, load viable_strategies CSV (from enumerate_strategies.py).
  2. Call find_istp_v2 to find the ISTP interval for each team.
  3. Save results to calibration/istp_results_v2.csv.

Resumes automatically — skips races already in the results file.

Run from project root:
    python calibration/run_calibration_v2.py
"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from tqdm import tqdm
from config import DATA_DIR

from calibration.find_istp_v2 import find_istp_race

STRAT_DIR   = os.path.join(DATA_DIR, 'strategies')
RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'istp_results_v2.csv')

pairs       = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
strategy_df = pd.read_csv(os.path.join(DATA_DIR, 'master_strategy.csv'))

# Resume: load existing results
if os.path.exists(RESULTS_PATH):
    existing = pd.read_csv(RESULTS_PATH)
    done_keys = set(zip(existing['Season'], existing['Round'],
                        existing['Team']))
    all_results = existing.to_dict('records')
    print(f"Resuming — {len(done_keys)} team-race pairs already done.")
else:
    existing, done_keys, all_results = pd.DataFrame(), set(), []

viable_files = sorted(glob.glob(
    os.path.join(STRAT_DIR, 'viable_strategies_*.csv')))
print(f"Found {len(viable_files)} viable strategy files.")

for vf in tqdm(viable_files, desc="Calibrating"):
    # Parse season and round from filename
    base = os.path.basename(vf)
    parts = base.replace('viable_strategies_', '').replace('.csv', '').split('_')
    season, rnd = int(parts[0]), int(parts[1])

    pr = pairs[(pairs['Season'] == season) & (pairs['Round'] == rnd)]
    if len(pr) == 0:
        continue
    pairs_row = pr.iloc[0]
    racename  = str(pairs_row['RaceName'])

    # Skip if both teams already done
    ta = str(pairs_row['TeamA'])
    tb = str(pairs_row['TeamB'])
    if (season, rnd, ta) in done_keys and (season, rnd, tb) in done_keys:
        continue

    try:
        race_results = find_istp_race(
            season, rnd, racename, vf,
            None, pairs_row, strategy_df)
        all_results.extend(race_results)

        # Save incrementally
        pd.DataFrame(all_results).to_csv(RESULTS_PATH, index=False)
        for r in race_results:
            done_keys.add((r['Season'], r['Round'], r['Team']))

    except Exception as e:
        print(f"\nERROR {season} R{rnd}: {e}")

results_df = pd.DataFrame(all_results)
results_df.to_csv(RESULTS_PATH, index=False)

n_total = len(results_df)
n_rat   = results_df['rationalised'].sum() if 'rationalised' in results_df else 0
print(f"\nDone. {n_total} team-race pairs.")
print(f"Rationalised: {n_rat} ({100*n_rat/max(n_total,1):.1f}%)")
if n_total > 0:
    print(f"\nTP distribution (rationalised only):")
    rat = results_df[results_df['rationalised']]
    if len(rat) > 0:
        print(f"  tp_low:  mean={rat['tp_low'].mean():.2f}  "
              f"std={rat['tp_low'].std():.2f}")
        print(f"  tp_high: mean={rat['tp_high'].mean():.2f}  "
              f"std={rat['tp_high'].std():.2f}")
