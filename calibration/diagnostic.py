"""
calibration/compare_d2_modes.py

Compares the three BLOCK pitted-branch d2 handling modes on a single
decision point (default Abu Dhabi 2021 lap 15):

  'none'    : d2 races the field normally after his recovery pit
  'ghost'   : d2 runs in a vacuum — no overtakes for/against him
  'tyrecap' : d2's effective tyre life capped at BLOCK_D2_TYRE_CAP

For each mode it runs both branches (block / pitted) N times and prints
the average finishing positions, so you can pick the mode that makes
d2 hold P3 better in the pitted branch without affecting d1_own/d1_opp.

Usage:
    python calibration/compare_d2_modes.py
    python calibration/compare_d2_modes.py --n-runs 50
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import simulate_counterfactual as sim

CAL_DIR = os.path.dirname(os.path.abspath(__file__))
DP_PATH = os.path.join(CAL_DIR, 'decision_points.csv')


def run(dp_row, n_runs):
    out = {}
    for branch in ('blocked', 'observed'):
        label = 'block' if branch == 'blocked' else 'pitted'
        orig_gb = sim.get_branches
        sim.get_branches = lambda t: [branch] if t == 'BLOCK' else orig_gb(t)
        res = sim.process_dp(dp_row, n_runs=n_runs)
        sim.get_branches = orig_gb
        if res:
            r = res[0]
            out[label] = {
                'd1own': r.get('FinalPos_d1own'),
                'd2'   : r.get('FinalPos_d2'),
                'd1opp': r.get('FinalPos_d1opp'),
                'DC'   : r.get('DeltaConstructors'),
                'DD'   : r.get('DeltaDrivers'),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--season', type=int, default=2021)
    ap.add_argument('--round',  type=int, default=22)
    ap.add_argument('--lap',    type=int, default=15)
    ap.add_argument('--n-runs', type=int, default=50)
    args = ap.parse_args()

    dp = pd.read_csv(DP_PATH)
    rows = dp[(dp['Season'] == args.season) & (dp['Round'] == args.round) &
              (dp['Lap'] == args.lap) & (dp['Type'] == 'BLOCK')]
    if rows.empty:
        print("Decision point not found")
        return
    dp_row      = rows.iloc[0].copy()
    dp_row.name = rows.index[0]

    print(f"{dp_row['RaceName']} {args.season} lap {args.lap}  "
          f"d1_own={dp_row['LeadDriverOwn']} d2={dp_row['SecondDriver']} "
          f"d1_opp={dp_row['LeadDriverOpp']}  ({args.n_runs} runs)\n")

    for mode in ('none', 'ghost', 'tyrecap'):
        sim.BLOCK_D2_PITTED_MODE = mode
        out = run(dp_row, args.n_runs)
        print(f"=== mode = {mode} ===")
        for label in ('block', 'pitted'):
            if label in out:
                o = out[label]
                print(f"  {label:7s}: "
                      f"d1own P{o['d1own']:.2f}  "
                      f"d2 P{o['d2']:.2f}  "
                      f"d1opp P{o['d1opp']:.2f}  "
                      f"DC={o['DC']:+.2f}  DD={o['DD']:+.2f}")
        # target check
        if 'block' in out and 'pitted' in out:
            b, p = out['block'], out['pitted']
            dd_ok = b['DD'] > p['DD']
            d2_ok = b['d2'] > p['d2']
            print(f"  -> DD bigger in block: {'YES' if dd_ok else 'no'}  |  "
                  f"d2 worse in block: {'YES' if d2_ok else 'no'}")
        print()


if __name__ == '__main__':
    main()