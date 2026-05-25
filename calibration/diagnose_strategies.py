"""
calibration/diagnose_strategies.py

Shows simulated vs observed strategies for the first 5 races,
using the exact same build_context as run_calibration.py.

Run from project root:
    python calibration/diagnose_strategies.py
"""
import sys, os, ast
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np

from config import DATA_DIR, POINTS_SYSTEMS
from models.race_state import RaceState, DriverState, Action
from models.dp_solver import simulate_full_race

# Reuse the actual calibration infrastructure
from calibration.run_calibration import (
    build_context, make_ds, make_schedule,
    build_used_history, parse_list, strategies_match
)

tyre_params    = pd.read_csv(os.path.join(DATA_DIR, 'tyre_params.csv'))
pit_loss_df    = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
sc_prob_df     = pd.read_csv(os.path.join(DATA_DIR, 'sc_prob.csv'))
pairs          = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
wet_mults      = pd.read_csv(os.path.join(DATA_DIR, 'wet_multipliers.csv'))
strategy_df    = pd.read_csv(os.path.join(DATA_DIR, 'master_strategy.csv'))

# Load first 5 races from master_laps
print("Loading race data...")
master_path = os.path.join(DATA_DIR, 'master_laps.csv')
race_laps_all = {}
for chunk in pd.read_csv(master_path, chunksize=100_000, low_memory=False):
    for (s, r), grp in chunk.groupby(['Season', 'Round']):
        key = (int(s), int(r))
        if key not in race_laps_all:
            race_laps_all[key] = []
        race_laps_all[key].append(grp)
    if len(race_laps_all) >= 5:
        break
race_laps_all = {k: pd.concat(v, ignore_index=True) for k, v in race_laps_all.items()}

N_RACES = 5
for (season, rnd), race_laps in list(race_laps_all.items())[:N_RACES]:
    pr = pairs[(pairs['Season'] == season) & (pairs['Round'] == rnd)]
    if len(pr) == 0:
        continue
    pairs_row = pr.iloc[0]
    racename  = pairs_row['RaceName']
    d1a = pairs_row['LeadDriverA']
    d1b = pairs_row['LeadDriverB']

    print(f"\n{'='*60}")
    print(f"{season} R{rnd}: {racename}")

    # Observed strategies
    def get_obs(driver):
        row = strategy_df[(strategy_df['Season'] == season) &
                          (strategy_df['Round']  == rnd) &
                          (strategy_df['Driver'] == driver)]
        if len(row) == 0:
            return [], []
        r = row.iloc[0]
        return parse_list(r['PitLaps']), parse_list(r['PitCompounds'])

    obs_stops_a, obs_cmp_a = get_obs(d1a)
    obs_stops_b, obs_cmp_b = get_obs(d1b)
    print(f"  {d1a} observed: stops={obs_stops_a}  compounds={obs_cmp_a}")
    print(f"  {d1b} observed: stops={obs_stops_b}  compounds={obs_cmp_b}")

    # Build context using real build_context
    try:
        ctx = build_context(racename, season, rnd, race_laps,
                            tyre_params, pit_loss_df, circuit_params,
                            sc_prob_df, wet_mults, pairs_row)
    except Exception as e:
        print(f"  build_context failed: {e}")
        continue

    print(f"  Available compounds: {ctx.available_dry_compounds}")
    print(f"  Compound ranks: {ctx.compound_rank_map}")
    print(f"  Cliff laps (ML): {ctx.cliff_lap_ml}")
    print(f"  Total laps: {ctx.total_laps}")

    # Build initial state from lap 1
    def get_lap1_row(drv):
        r = race_laps[(race_laps['Driver'] == drv) &
                      (race_laps['LapNumber'] == 1)]
        return r.iloc[0] if len(r) > 0 else None

    def safe_row(drv):
        row = get_lap1_row(drv)
        return row if row is not None else pd.Series(dtype=object)

    histories = {}
    for drv in [d1a, d1b]:
        if drv and pd.notna(drv):
            histories[drv] = race_laps[race_laps['Driver'] == drv]\
                .sort_values('LapNumber')

    initial_state = RaceState(
        lap=1,
        d1a=make_ds(safe_row(d1a), frozenset(), histories.get(d1a)),
        d2a=make_ds(safe_row(d1a), frozenset(), histories.get(d1a)),  # placeholder
        d1b=make_ds(safe_row(d1b), frozenset(), histories.get(d1b)),
        d2b=make_ds(safe_row(d1b), frozenset(), histories.get(d1b)),  # placeholder
    )

    def get_pos(drv):
        r = race_laps[(race_laps['Driver'] == drv) &
                      (race_laps['LapNumber'] == 1)]
        if len(r) == 0:
            return 10
        v = r['Position'].iloc[0]
        return int(v) if pd.notna(v) else 10

    initial_cum = {
        'd1a': get_pos(d1a) * 0.5,
        'd2a': get_pos(d1a) * 0.5 + 0.1,
        'd1b': get_pos(d1b) * 0.5,
        'd2b': get_pos(d1b) * 0.5 + 0.1,
    }

    d1b_sched = make_schedule(d1b, race_laps)

    print(f"  d1a start: compound={initial_state.d1a.compound} "
          f"age={initial_state.d1a.tyre_age} pos={initial_state.d1a.position}")

    # Simulate for TP=0.0, 0.5, 1.0
    for tp in [0.0, 0.5, 1.0]:
        try:
            sim_stops, sim_cmp = simulate_full_race(
                ctx, initial_state, dict(initial_cum), d1b_sched, {}, tp
            )
            window = max(3, int(0.05 * ctx.total_laps))
            match = strategies_match(sim_stops, obs_stops_a,
                                     sim_cmp, obs_cmp_a, ctx.total_laps)
            print(f"  TP={tp:.1f} -> sim stops={sim_stops}  "
                  f"compounds={sim_cmp}  match={match}")
        except Exception as e:
            print(f"  TP={tp:.1f} -> ERROR: {e}")
