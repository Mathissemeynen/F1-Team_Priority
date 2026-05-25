"""
scripts/validate_model.py

Loads the 2021 Abu Dhabi Grand Prix, builds a RaceContext and RaceState
from the actual starting conditions, and runs the DP model at TP=0.0, 0.5, 1.0.
Prints the recommended strategy for each TP and compares to what actually happened.

Run from thesis_project/ root: python scripts/validate_model.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR, POINTS_SYSTEMS

from models.race_state import RaceState, DriverState, Action
from models.race_context import RaceContext
from models.dp_solver import make_solver

TARGET_RACE = 'Abu Dhabi Grand Prix'
TARGET_SEASON = 2021
TARGET_ROUND = 22  # adjust if needed

# ── Load parameter tables ─────────────────────────────────────────────────────

master = pd.read_csv(os.path.join(DATA_DIR, 'master_laps.csv'))
tyre_params = pd.read_csv(os.path.join(DATA_DIR, 'tyre_params.csv'))
pit_loss_df = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
sc_prob_df = pd.read_csv(os.path.join(DATA_DIR, 'sc_prob.csv'))
pairs = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))

race_laps = master[
    (master['Season'] == TARGET_SEASON) & (master['Round'] == TARGET_ROUND)
].copy()

race_pair = pairs[
    (pairs['Season'] == TARGET_SEASON) & (pairs['Round'] == TARGET_ROUND)
].iloc[0]

print(f"\nValidating: {TARGET_RACE} {TARGET_SEASON}")
print(f"  Team A: {race_pair['TeamA']} | Lead: {race_pair['LeadDriverA']} | Second: {race_pair['SecondDriverA']}")
print(f"  Team B: {race_pair['TeamB']} | Lead: {race_pair['LeadDriverB']} | Second: {race_pair['SecondDriverB']}")

# ── Build RaceContext ─────────────────────────────────────────────────────────

def get_tyre_param(param_name, compound, default=0.0):
    row = tyre_params[
        (tyre_params['RaceName'] == TARGET_RACE) &
        (tyre_params['Compound'] == compound) &
        (tyre_params['tyre_params_available'] == True)
    ]
    return float(row[param_name].values[0]) if len(row) > 0 else default

compounds = ['SOFT', 'MEDIUM', 'HARD']
base_pace = {c: get_tyre_param('base_pace_sec', c, 90.0) for c in compounds}
deg_pre = {c: get_tyre_param('deg_pre', c, 0.05) for c in compounds}
deg_post = {c: get_tyre_param('deg_post', c, 0.20) for c in compounds}
cliff_lap = {c: int(get_tyre_param('cliff_lap', c, 25)) for c in compounds}
fuel_coeff = {c: get_tyre_param('fuel_coeff', c, 0.035) for c in compounds}
gap_coeff = {c: get_tyre_param('gap_coeff', c, 0.0) for c in compounds}

pit_row = pit_loss_df[pit_loss_df['RaceName'] == TARGET_RACE]
pit_loss = float(pit_row['pit_loss_sec'].values[0]) if len(pit_row) > 0 else 22.0

sc_row = sc_prob_df[sc_prob_df['RaceName'] == TARGET_RACE]
sc_prob = float(sc_row['sc_prob'].values[0]) if len(sc_row) > 0 else 0.05
vsc_prob = float(sc_row['vsc_prob'].values[0]) if len(sc_row) > 0 else 0.03

cp_row = circuit_params[circuit_params['RaceName'] == TARGET_RACE]
kappa = float(cp_row['fuel_kpl'].values[0]) if len(cp_row) > 0 else 1.55

total_laps = int(race_laps['TotalLaps'].iloc[0]) if len(race_laps) > 0 else 58
starting_fuel = kappa * total_laps + 1.20 * 0.72

# Championship context (standings before this race)
def get_driver_pts(driver_code):
    row = race_laps[race_laps['Driver'] == driver_code]
    return float(row['DriverPtsBefore'].iloc[0]) if len(row) > 0 else 0.0

def get_team_pts(team_name):
    row = race_laps[race_laps['Team'] == team_name]
    return float(row['TeamPtsBefore'].iloc[0]) if len(row) > 0 else 0.0

d1a_pts = get_driver_pts(race_pair['LeadDriverA'])
d1b_pts = get_driver_pts(race_pair['LeadDriverB'])
d2a_pts = get_driver_pts(race_pair['SecondDriverA'])
team_a_pts = get_team_pts(race_pair['TeamA'])
team_b_pts = get_team_pts(race_pair['TeamB'])
races_remaining = int(race_laps['RacesRemaining'].iloc[0]) if len(race_laps) > 0 else 0

ctx = RaceContext(
    total_laps=total_laps,
    season=TARGET_SEASON,
    race_name=TARGET_RACE,
    pit_loss_sec=pit_loss,
    sc_pit_loss_sec=pit_loss - 11.0,  # ~11s reduction under SC
    base_pace=base_pace,
    deg_pre=deg_pre,
    deg_post=deg_post,
    cliff_lap=cliff_lap,
    fuel_coeff=fuel_coeff,
    gap_coeff=gap_coeff,
    fuel_kappa=kappa,
    starting_fuel=starting_fuel,
    sc_prob=sc_prob,
    vsc_prob=vsc_prob,
    sc_duration_rate=0.20,
    driver_pts_delta=d1a_pts - d1b_pts,
    team_pts_delta=team_a_pts - team_b_pts,
    intra_team_delta=d1a_pts - d2a_pts,
    races_remaining=races_remaining,
    points_system=POINTS_SYSTEMS[TARGET_SEASON],
    available_dry_compounds=compounds,
    wet_compounds_available=False,
)

print(f"\nRaceContext built:")
print(f"  Total laps: {ctx.total_laps} | Pit loss: {ctx.pit_loss_sec:.1f}s | Kappa: {ctx.fuel_kappa:.2f}")
print(f"  Base pace SOFT={ctx.base_pace.get('SOFT','?'):.2f}s  MEDIUM={ctx.base_pace.get('MEDIUM','?'):.2f}s  HARD={ctx.base_pace.get('HARD','?'):.2f}s")
print(f"  Deg pre  SOFT={ctx.deg_pre.get('SOFT','?'):.3f}  MEDIUM={ctx.deg_pre.get('MEDIUM','?'):.3f}  HARD={ctx.deg_pre.get('HARD','?'):.3f} s/lap")
print(f"  Cliff    SOFT={ctx.cliff_lap.get('SOFT','?')}  MEDIUM={ctx.cliff_lap.get('MEDIUM','?')}  HARD={ctx.cliff_lap.get('HARD','?')} laps")
print(f"  Driver pts delta (A-B): {ctx.driver_pts_delta:.1f}")

# ── Build initial RaceState from lap 1 data ───────────────────────────────────

def get_starting_state(driver_code, season):
    lap1 = race_laps[
        (race_laps['Driver'] == driver_code) & (race_laps['LapNumber'] == 1)
    ]
    if len(lap1) == 0:
        print(f"  WARNING: No lap 1 data for {driver_code}. Using defaults.")
        return DriverState('MEDIUM', 1, 10, frozenset({'MEDIUM'}), 999.0)

    row = lap1.iloc[0]
    compound = str(row['Compound'])

    # Q2 tyre rule: pre-2022 top-10 starters use their Q2 tyre (age=1)
    # 2022+: all drivers start on age=0
    starts_on_q2 = bool(row.get('StartsOnQ2Tyre', False))
    tyre_age = 1 if starts_on_q2 else 0

    position = int(row['Position']) if pd.notna(row['Position']) else 10
    gap = float(row['GapToAhead_sec']) if pd.notna(row.get('GapToAhead_sec', np.nan)) else 999.0

    used = frozenset({compound} & {'SOFT', 'MEDIUM', 'HARD'})
    return DriverState(compound, tyre_age, position, used, gap)

d1a_state = get_starting_state(race_pair['LeadDriverA'], TARGET_SEASON)
d2a_state = get_starting_state(race_pair['SecondDriverA'], TARGET_SEASON)
d1b_state = get_starting_state(race_pair['LeadDriverB'], TARGET_SEASON)
d2b_state = get_starting_state(race_pair['SecondDriverB'], TARGET_SEASON)

initial_state = RaceState(lap=1, d1a=d1a_state, d2a=d2a_state, d1b=d1b_state, d2b=d2b_state)
print(f"\nInitial state:")
print(f"  d1a ({race_pair['LeadDriverA']}): {d1a_state.compound} age={d1a_state.tyre_age} pos={d1a_state.position}")
print(f"  d2a ({race_pair['SecondDriverA']}): {d2a_state.compound} age={d2a_state.tyre_age} pos={d2a_state.position}")
print(f"  d1b ({race_pair['LeadDriverB']}): {d1b_state.compound} age={d1b_state.tyre_age} pos={d1b_state.position}")
print(f"  d2b ({race_pair['SecondDriverB']}): {d2b_state.compound} age={d2b_state.tyre_age} pos={d2b_state.position}")

# Build Team B's observed action schedule from data
def build_schedule(driver_code):
    """Build {lap -> Action} for a driver from observed pit data."""
    schedule = {}
    driver_laps = race_laps[race_laps['Driver'] == driver_code].sort_values('LapNumber')
    for _, row in driver_laps.iterrows():
        lap = int(row['LapNumber'])
        pit = bool(row.get('PitInThisLap', False))
        compound = str(row['Compound'])
        next_compound = str(row['CompoundNextStint']) if pd.notna(row.get('CompoundNextStint')) else compound
        schedule[lap] = Action(pit, next_compound if pit else compound,
                               False, compound)  # d2 slot unused here
    return schedule

d1b_schedule = build_schedule(race_pair['LeadDriverB'])
d2b_schedule = build_schedule(race_pair['SecondDriverB'])

# Initial cumulative times (estimated from starting positions)
# Assign small time gaps proportional to starting grid order
initial_cum_times = {
    'd1a': d1a_state.position * 0.5,
    'd2a': d2a_state.position * 0.5,
    'd1b': d1b_state.position * 0.5,
    'd2b': d2b_state.position * 0.5,
}

# ── Run the DP solver at TP = 0.0, 0.5, 1.0 ──────────────────────────────────

print("\n" + "="*60)
print("RUNNING DP SOLVER (this may take several minutes)")
print("="*60)

for tp in [0.0, 0.5, 1.0]:
    print(f"\n--- TP = {tp} ---")
    V, optimal_action_fn, clear = make_solver(ctx, initial_cum_times, d1b_schedule, d2b_schedule)

    # Simulate forward lap by lap using the optimal action at each step
    state = initial_state
    cum = dict(initial_cum_times)
    pit_laps_d1a = []
    pit_laps_d2a = []

    for lap in range(1, ctx.total_laps + 1):
        state_at_lap = RaceState(lap, state.d1a, state.d2a, state.d1b, state.d2b)
        action = optimal_action_fn(state_at_lap, tp)
        if action is None:
            break

        if action.d1a_pit:
            pit_laps_d1a.append((lap, action.d1a_compound))
        if action.d2a_pit:
            pit_laps_d2a.append((lap, action.d2a_compound))

        # Advance state
        from models.transition import transition as _transition
        d1b_act = d1b_schedule.get(lap, Action(False, state.d1b.compound, False, state.d2b.compound))
        d2b_act = d2b_schedule.get(lap, Action(False, state.d2b.compound, False, state.d2b.compound))
        state, _ = _transition(state_at_lap, action, ctx, cum, tp, d1b_act, d2b_act)

    print(f"  d1a ({race_pair['LeadDriverA']}) pit stops: {pit_laps_d1a}")
    print(f"  d2a ({race_pair['SecondDriverA']}) pit stops: {pit_laps_d2a}")
    print(f"  Final positions: d1a={state.d1a.position}  d2a={state.d2a.position}  "
          f"d1b={state.d1b.position}  d2b={state.d2b.position}")
    clear()

# ── Print what actually happened ──────────────────────────────────────────────

print("\n" + "="*60)
print("WHAT ACTUALLY HAPPENED:")
print("="*60)
for driver, label in [
    (race_pair['LeadDriverA'], 'd1a'), (race_pair['SecondDriverA'], 'd2a'),
    (race_pair['LeadDriverB'], 'd1b'), (race_pair['SecondDriverB'], 'd2b')
]:
    driver_laps = race_laps[race_laps['Driver'] == driver].sort_values('LapNumber')
    pit_rows = driver_laps[driver_laps['PitInThisLap'] == True]
    stops = [(int(r['LapNumber']), str(r.get('CompoundNextStint', '?')))
             for _, r in pit_rows.iterrows()]
    final_pos = int(driver_laps['Position'].iloc[-1]) if len(driver_laps) > 0 else '?'
    print(f"  {label} ({driver}): pits at {stops} | final pos = {final_pos}")
