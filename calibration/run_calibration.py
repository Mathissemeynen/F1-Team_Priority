"""
calibration/run_calibration.py

Race-level ISTP calibration.

For each race and each target team, we ask:
"For what values of TP does the model produce a strategy that is
structurally consistent with what the team actually did?"

Structural consistency means:
  1. Same number of pit stops (NStops must match exactly).
  2. Same compound sequence (e.g. MEDIUM -> HARD must match MEDIUM -> HARD).
  3. Each pit stop falls within a timing window of ±STOP_WINDOW laps of the
     observed stop lap.

The timing window is dynamic: it is the larger of STOP_WINDOW_ABS laps
(absolute floor) and STOP_WINDOW_PCT percent of the race distance.
This means on a 78-lap Monaco race the window is larger than on a
44-lap Belgian race in relative terms, matching the intuition that
lap-level precision is less meaningful on longer circuits.

Search procedure (coarse-to-fine):
  1. Evaluate TP at {0.0, 0.25, 0.5, 0.75, 1.0}.
  2. For each adjacent pair where consistency flips, binary search to
     precision FINE_PRECISION.
  3. The result is one [tp_low, tp_high] interval per team per race.

Output: calibration/istp_results.csv with one row per team per race.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
import traceback
import ast

from config import DATA_DIR, MODELS_DIR, POINTS_SYSTEMS
from models.race_state import RaceState, DriverState, Action
from models.race_context import RaceContext
from models.dp_solver import make_solver
from models.tyre_predictor import predict_degradation_increment, predict_cliff_lap
from models.actions import get_valid_actions
from models.transition import transition, compute_terminal_reward

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), 'istp_results.csv')
N_WORKERS   = max(1, mp.cpu_count() - 1)

# Strategy matching parameters
STOP_WINDOW_ABS = 3     # minimum lap tolerance per stop
STOP_WINDOW_PCT = 0.05  # 5% of race distance (e.g. 3 laps on 58-lap race)
COARSE_GRID     = [0.0, 0.25, 0.5, 0.75, 1.0]
FINE_PRECISION  = 0.05


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_list(s):
    """Parse a string representation of a Python list."""
    try:
        return ast.literal_eval(str(s))
    except Exception:
        return []


def stop_window(total_laps):
    return max(STOP_WINDOW_ABS, int(STOP_WINDOW_PCT * total_laps))


def strategies_match(sim_stops: list, obs_stops: list,
                     sim_compounds: list, obs_compounds: list,
                     total_laps: int) -> bool:
    """
    Return True if simulated and observed strategies are structurally consistent:
      1. Same number of stops.
      2. Same compound sequence.
      3. Each stop within ±window laps of the corresponding observed stop.
    """
    if len(sim_stops) != len(obs_stops):
        return False
    if len(sim_compounds) != len(obs_compounds):
        return False
    for sc, oc in zip(sim_compounds, obs_compounds):
        if str(sc).upper() != str(oc).upper():
            return False
    window = stop_window(total_laps)
    for ss, os_ in zip(sim_stops, obs_stops):
        if abs(int(ss) - int(os_)) > window:
            return False
    return True


def make_ds(row, used, driver_history=None):
    compound = str(row.get('Compound', 'MEDIUM'))
    age_val  = row.get('TyreAge', row.get('TyreLife', None))
    if pd.isna(age_val) or age_val is None:
        if row.get('PitOutThisLap', False):
            age = 0
        elif driver_history is not None:
            current_lap = int(row.get('LapNumber', 0))
            prior = driver_history[
                driver_history['LapNumber'] < current_lap
            ].sort_values('LapNumber', ascending=False)
            age = None
            for _, ref in prior.iterrows():
                ref_age = ref.get('TyreAge', ref.get('TyreLife', None))
                if pd.notna(ref_age):
                    age = int(ref_age) + (current_lap - int(ref['LapNumber']))
                    break
            if age is None:
                age = 1
        else:
            age = 1
    else:
        age = int(age_val)
    pos = int(row.get('Position', 10))
    gap = float(row.get('GapToAhead_sec', 999.0))
    if pd.isna(gap): gap = 999.0
    # Always include the current compound in used_compounds
    DRY_ALL = {'SOFT','MEDIUM','HARD','SUPERSOFT','ULTRASOFT','HYPERSOFT'}
    if compound in DRY_ALL:
        used = frozenset(used | {compound})
    return DriverState(compound, age, pos, used, gap)


def build_used_history(driver_code, race_laps):
    drv = race_laps[race_laps['Driver'] == driver_code].sort_values('LapNumber')
    used, history = frozenset(), {}
    for _, row in drv.iterrows():
        c = str(row.get('Compound', ''))
        DRY_ALL = {'SOFT','MEDIUM','HARD','SUPERSOFT','ULTRASOFT','HYPERSOFT'}
        if c in DRY_ALL:
            used = frozenset(used | {c})
        history[int(row['LapNumber'])] = used
    return history


def make_schedule(driver_code, race_laps):
    if not driver_code or pd.isna(driver_code):
        return {}
    drv = race_laps[race_laps['Driver'] == driver_code].sort_values('LapNumber')
    sched = {}
    for _, row in drv.iterrows():
        lap = int(row['LapNumber'])
        pit = bool(row.get('PitInThisLap', False))
        compound = str(row.get('Compound', 'MEDIUM'))
        nxt = str(row.get('CompoundNextStint', compound))
        if pd.isna(nxt) or nxt == 'nan': nxt = compound
        sched[lap] = Action(pit, nxt if pit else compound, False, compound)
    return sched


def build_context(racename, season, rnd, race_laps,
                  tyre_params, pit_loss_df, circuit_params,
                  sc_prob_df, wet_mults, pairs_row):
    def get_param(compound, col, default):
        row = tyre_params[
            (tyre_params['RaceName'] == racename) &
            (tyre_params['Compound'] == compound) &
            (tyre_params['tyre_params_available'] == True)
        ]
        return float(row[col].values[0]) if len(row) > 0 else default

    # Read actual dry compounds used in this race, ranked hardest->softest
    HARDNESS_ORDER = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']
    all_dry = [c for c in race_laps['Compound'].dropna().astype(str).unique()
               if c not in ('', 'nan', 'UNKNOWN', 'INTERMEDIATE', 'WET')]
    compounds = sorted(set(all_dry),
                       key=lambda c: HARDNESS_ORDER.index(c)
                       if c in HARDNESS_ORDER else 99)[:3]
    if not compounds:
        compounds = ['SOFT', 'MEDIUM', 'HARD']
    has_wet = bool(race_laps['Rainfall'].any()) \
        if 'Rainfall' in race_laps.columns else False
    compounds_ext = compounds + ['INTERMEDIATE'] if has_wet else compounds

    # Compound rank map: hardest=1, middle=2, softest=3
    compound_rank_map = {c: i+1 for i, c in enumerate(compounds)}

    wheel_era = 1 if season >= 2022 else 0

    # Build ML tyre predictor closure for this race
    try:
        _model_path = os.path.join(MODELS_DIR, 'tyre_model.pkl')
        if os.path.exists(_model_path):
            def _make_predictor(track, wheel, strength, cpos):
                def predictor(tyre_life, compound_rank, fuel_load_kg, gap_for_reg):
                    return predict_degradation_increment(
                        tyre_life=tyre_life, compound_rank=compound_rank,
                        track_layout=track, wheel_era=wheel, stint_number=1,
                        fuel_load_kg=fuel_load_kg, gap_for_reg=gap_for_reg,
                        team_strength_ratio=strength, constructor_pos=cpos,
                        models_dir=MODELS_DIR)
                return predictor
            tyre_predictor_fn = _make_predictor(
                racename, wheel_era, team_strength, constructor_pos_val)
            cliff_lap_ml = {}
            total_laps_race = int(race_laps['LapNumber'].max())
            for c in compounds:
                rank = compound_rank_map.get(c, 2)
                cliff_lap_ml[c] = predict_cliff_lap(
                    compound_rank=rank, track_layout=racename,
                    wheel_era=wheel_era, team_strength_ratio=team_strength,
                    constructor_pos=constructor_pos_val,
                    total_laps=total_laps_race, models_dir=MODELS_DIR)
        else:
            tyre_predictor_fn = None
            cliff_lap_ml = {}
    except Exception as _ml_err:
        tyre_predictor_fn = None
        cliff_lap_ml = {}

    # If ML cliff detection failed, use sensible defaults based on compound rank
    # rank 1=hardest (longest life), rank 3=softest (cliffs earliest)
    CLIFF_DEFAULTS_BY_RANK = {1: 30, 2: 22, 3: 15}
    if not cliff_lap_ml:
        cliff_lap_ml = {
            c: CLIFF_DEFAULTS_BY_RANK.get(compound_rank_map.get(c, 2), 22)
            for c in compounds
        }

    base_pace  = {c: get_param(c, 'base_pace_sec', 90.0) for c in compounds_ext}
    deg_pre    = {c: get_param(c, 'deg_pre',  0.05) for c in compounds_ext}
    deg_post   = {c: get_param(c, 'deg_post', 0.20) for c in compounds_ext}
    cliff_lap  = {c: int(get_param(c, 'cliff_lap', 25)) for c in compounds_ext}
    fuel_coeff = {c: get_param(c, 'fuel_coeff', 0.035) for c in compounds_ext}
    gap_coeff  = {c: get_param(c, 'gap_coeff', 0.0) for c in compounds_ext}

    pit_row    = pit_loss_df[pit_loss_df['RaceName'] == racename]
    pit_loss   = float(pit_row['pit_loss_sec'].values[0]) \
        if len(pit_row) > 0 else 22.0
    sc_pit     = max(5.0, pit_loss - 11.0)

    sc_row   = sc_prob_df[sc_prob_df['RaceName'] == racename]
    sc_prob  = float(sc_row['sc_prob'].values[0])  if len(sc_row) > 0 else 0.05
    vsc_prob = float(sc_row['vsc_prob'].values[0]) \
        if (len(sc_row) > 0 and 'vsc_prob' in sc_row.columns) else 0.03

    cp_row = circuit_params[circuit_params['RaceName'] == racename]
    kappa  = float(cp_row['fuel_kpl'].values[0]) if len(cp_row) > 0 else 1.7
    total_laps    = int(race_laps['TotalLaps'].iloc[0])
    starting_fuel = kappa * total_laps + 1.20 * 0.72

    wm = wet_mults.iloc[0] if len(wet_mults) > 0 else None
    wet_pace = float(wm['wet_pace_multiplier'])    if wm is not None else 1.08
    wet_deg  = float(wm['wet_deg_pre_multiplier']) if wm is not None else 1.20

    def gpts(d):
        r = race_laps[race_laps['Driver'] == d]
        return float(r['DriverPtsBefore'].iloc[0]) if len(r) > 0 else 0.0
    def tpts(t):
        r = race_laps[race_laps['Team'] == t]
        return float(r['TeamPtsBefore'].iloc[0]) if len(r) > 0 else 0.0

    d1a_pts = gpts(pairs_row['LeadDriverA'])
    d1b_pts = gpts(pairs_row['LeadDriverB'])
    d2a_pts = gpts(pairs_row.get('SecondDriverA', ''))
    ta_pts  = tpts(pairs_row['TeamA'])

    # Team strength for ML predictor (needs tpts, so placed here)
    leader_pts = max(1.0, float(race_laps['TeamPtsBefore'].max())
                     if 'TeamPtsBefore' in race_laps.columns else 1.0)
    team_pts_val = tpts(pairs_row['TeamA'])
    team_strength = float(np.clip(team_pts_val / leader_pts, 0.0, 1.0))
    constructor_pos_val = 5
    tb_pts  = tpts(pairs_row['TeamB'])
    if 'RacesRemaining' in race_laps.columns:
        rr_val = race_laps['RacesRemaining'].iloc[0]
        try:
            races_rem = int(float(str(rr_val)))
        except (ValueError, TypeError):
            races_rem = 0
    else:
        races_rem = 0

    from models.race_context import RaceContext
    # Base pace: estimated from observed early-stint lap times per compound
    # Use tyre_params base_pace as fallback if ML predictor is active
    # (base_pace is still needed for the absolute lap time reference)
    base_pace_for_ctx = {}
    for c in compounds_ext:
        bp = get_param(c, 'base_pace_sec', 90.0)
        # Sanity: reject obviously broken base pace values
        base_pace_for_ctx[c] = bp if 60.0 < bp < 130.0 else 90.0

    # SC pit loss fix: under SC the time loss is only ~6s not 22s
    sc_pit_fixed = max(5.0, pit_loss * 0.28)

    return RaceContext(
        total_laps=total_laps, season=season, race_name=racename,
        pit_loss_sec=pit_loss, sc_pit_loss_sec=sc_pit_fixed,
        base_pace=base_pace_for_ctx, deg_pre=deg_pre, deg_post=deg_post,
        cliff_lap=cliff_lap, fuel_coeff=fuel_coeff, gap_coeff=gap_coeff,
        wet_pace_multiplier=wet_pace, wet_deg_multiplier=wet_deg,
        fuel_kappa=kappa, starting_fuel=starting_fuel,
        sc_prob=sc_prob, vsc_prob=vsc_prob, sc_duration_rate=0.20,
        driver_pts_delta=d1a_pts - d1b_pts,
        team_pts_delta=ta_pts - tb_pts,
        intra_team_delta=d1a_pts - d2a_pts,
        races_remaining=races_rem,
        points_system=POINTS_SYSTEMS.get(season, POINTS_SYSTEMS[2021]),
        available_dry_compounds=compounds,
        wet_compounds_available=has_wet,
        compound_rank_map=compound_rank_map,
        tyre_predictor_fn=tyre_predictor_fn,
        cliff_lap_ml=cliff_lap_ml,
        team_strength_ratio=team_strength,
        constructor_pos=constructor_pos_val,
        wheel_era=wheel_era,
    )


def simulate_race_strategy(ctx, initial_state, initial_cum,
                           d1b_sched, d2b_sched, tp):
    """
    Simulate the full race from initial_state under given TP.
    Returns (pit_laps_d1a, pit_compounds_d1a) — the strategy for Team A's
    lead driver.
    """
    _, optimal_action_fn, _ = make_solver(ctx, initial_cum, d1b_sched, d2b_sched)

    state     = initial_state
    cum_times = dict(initial_cum)
    pit_laps, pit_compounds = [], []

    guard = 0
    while state.lap <= ctx.total_laps and guard < ctx.total_laps + 5:
        guard += 1
        action = optimal_action_fn(state, tp)
        if action is None:
            break

        if action.d1a_pit:
            pit_laps.append(state.lap)
            pit_compounds.append(action.d1a_compound)

        d1b_act = d1b_sched.get(
            state.lap,
            Action(False, state.d1b.compound, False, state.d2b.compound)
        )
        d2b_act = d2b_sched.get(
            state.lap,
            Action(False, state.d2b.compound, False, state.d2b.compound)
        )
        state, _ = transition(state, action, ctx, cum_times, tp, d1b_act, d2b_act)

    return pit_laps, pit_compounds


def find_istp_race(ctx, initial_state, initial_cum,
                   d1b_sched, d2b_sched,
                   obs_stops, obs_compounds, total_laps):
    """
    Find [tp_low, tp_high] where simulated strategy matches observed strategy.
    Uses coarse-then-fine search.
    """
    def is_consistent(tp):
        sim_stops, sim_compounds = simulate_race_strategy(
            ctx, initial_state, initial_cum, d1b_sched, d2b_sched, tp
        )
        return strategies_match(sim_stops, obs_stops, sim_compounds,
                                obs_compounds, total_laps)

    # Coarse pass
    coarse_results = [(tp, is_consistent(tp)) for tp in COARSE_GRID]
    matching = [tp for tp, ok in coarse_results if ok]

    if not matching:
        return None, None

    tp_low  = min(matching)
    tp_high = max(matching)

    # Refine lower boundary
    idx_low = COARSE_GRID.index(tp_low)
    if idx_low > 0:
        left, right = COARSE_GRID[idx_low - 1], tp_low
        while right - left > FINE_PRECISION:
            mid = round((left + right) / 2, 4)
            if is_consistent(mid):
                right = mid
            else:
                left  = mid
        tp_low = round(right, 4)
    else:
        tp_low = 0.0

    # Refine upper boundary
    idx_high = COARSE_GRID.index(max(matching))
    if idx_high < len(COARSE_GRID) - 1:
        left, right = tp_high, COARSE_GRID[idx_high + 1]
        while right - left > FINE_PRECISION:
            mid = round((left + right) / 2, 4)
            if is_consistent(mid):
                left  = mid
            else:
                right = mid
        tp_high = round(left, 4)
    else:
        tp_high = 1.0

    return tp_low, tp_high


def calibrate_race(args):
    (season, rnd, racename, race_laps,
     tyre_params, pit_loss_df, circuit_params,
     sc_prob_df, wet_mults, pairs_row, strategy_df) = args

    results = []
    try:
        ctx = build_context(racename, season, rnd, race_laps,
                            tyre_params, pit_loss_df, circuit_params,
                            sc_prob_df, wet_mults, pairs_row)

        d1a = pairs_row['LeadDriverA']
        d2a = pairs_row.get('SecondDriverA')
        d1b = pairs_row['LeadDriverB']
        d2b = pairs_row.get('SecondDriverB')

        d1b_sched = make_schedule(d1b, race_laps)
        d2b_sched = make_schedule(d2b, race_laps)

        # Build driver histories for tyre age imputation
        histories = {}
        for drv in [d1a, d2a, d1b, d2b]:
            if drv and pd.notna(drv):
                histories[drv] = race_laps[race_laps['Driver'] == drv].sort_values('LapNumber')

        used_d1a = build_used_history(d1a, race_laps)
        used_d2a = build_used_history(d2a, race_laps) if d2a else {}
        used_d1b = build_used_history(d1b, race_laps)
        used_d2b = build_used_history(d2b, race_laps) if d2b else {}

        def get_lap1_pos(drv):
            if not drv or pd.isna(drv): return 10
            r = race_laps[(race_laps['Driver'] == drv) & (race_laps['LapNumber'] == 1)]
            if len(r) == 0: return 10
            v = r['Position'].iloc[0]
            return int(v) if pd.notna(v) else 10

        initial_cum = {k: get_lap1_pos(d) * 0.5
                       for k, d in [('d1a',d1a),('d2a',d2a),('d1b',d1b),('d2b',d2b)]}

        # Build initial state from lap 1 observations
        def get_lap1_row(drv):
            if not drv or pd.isna(drv): return None
            r = race_laps[(race_laps['Driver'] == drv) & (race_laps['LapNumber'] == 1)]
            return r.iloc[0] if len(r) > 0 else None

        def safe_row(drv):
            row = get_lap1_row(drv)
            return row if row is not None else pd.Series(dtype=object)

        initial_state = RaceState(
            lap=1,
            d1a=make_ds(safe_row(d1a), frozenset(), histories.get(d1a)),
            d2a=make_ds(safe_row(d2a), frozenset(), histories.get(d2a)),
            d1b=make_ds(safe_row(d1b), frozenset(), histories.get(d1b)),
            d2b=make_ds(safe_row(d2b), frozenset(), histories.get(d2b)),
        )

        # Get observed strategies from strategy_df
        def get_obs_strategy(driver):
            row = strategy_df[
                (strategy_df['Season'] == season) &
                (strategy_df['Round'] == rnd) &
                (strategy_df['Driver'] == driver)
            ]
            if len(row) == 0:
                return [], []
            r = row.iloc[0]
            return parse_list(r['PitLaps']), parse_list(r['PitCompounds'])

        # Calibrate Team A (lead driver perspective)
        obs_stops_a, obs_compounds_a = get_obs_strategy(d1a)

        tp_low, tp_high = find_istp_race(
            ctx, initial_state, initial_cum,
            d1b_sched, d2b_sched,
            obs_stops_a, obs_compounds_a,
            ctx.total_laps
        )

        results.append({
            'Season':       season,
            'Round':        rnd,
            'RaceName':     racename,
            'Team':         pairs_row['TeamA'],
            'LeadDriver':   d1a,
            'ObsStops':     str(obs_stops_a),
            'ObsCompounds': str(obs_compounds_a),
            'tp_low':       tp_low,
            'tp_high':      tp_high,
            'rationalised': tp_low is not None,
        })

        # ── Calibrate Team B (swap roles: B is now the optimising agent) ─────
        # Build a mirrored context with Team B as "Team A"
        pairs_row_b = pairs_row.copy()
        pairs_row_b['TeamA']        = pairs_row['TeamB']
        pairs_row_b['TeamB']        = pairs_row['TeamA']
        pairs_row_b['LeadDriverA']  = pairs_row['LeadDriverB']
        pairs_row_b['LeadDriverB']  = pairs_row['LeadDriverA']
        if 'SecondDriverA' in pairs_row and 'SecondDriverB' in pairs_row:
            pairs_row_b['SecondDriverA'] = pairs_row['SecondDriverB']
            pairs_row_b['SecondDriverB'] = pairs_row['SecondDriverA']

        ctx_b = build_context(racename, season, rnd, race_laps,
                              tyre_params, pit_loss_df, circuit_params,
                              sc_prob_df, wet_mults, pairs_row_b)

        # Team A's observed schedule becomes the exogenous input for Team B
        d1a_sched = make_schedule(d1a, race_laps)
        d2a_sched = make_schedule(d2a, race_laps) if d2a else {}

        # Initial state is the same race, just with driver roles swapped
        initial_state_b = RaceState(
            lap=1,
            d1a=make_ds(safe_row(d1b), frozenset(), histories.get(d1b)),
            d2a=make_ds(safe_row(d2b), frozenset(), histories.get(d2b)),
            d1b=make_ds(safe_row(d1a), frozenset(), histories.get(d1a)),
            d2b=make_ds(safe_row(d2a), frozenset(), histories.get(d2a)),
        )

        initial_cum_b = {
            'd1a': get_lap1_pos(d1b) * 0.5,
            'd2a': get_lap1_pos(d2b) * 0.5,
            'd1b': get_lap1_pos(d1a) * 0.5,
            'd2b': get_lap1_pos(d2a) * 0.5,
        }

        obs_stops_b, obs_compounds_b = get_obs_strategy(d1b)

        tp_low_b, tp_high_b = find_istp_race(
            ctx_b, initial_state_b, initial_cum_b,
            d1a_sched, d2a_sched,
            obs_stops_b, obs_compounds_b,
            ctx_b.total_laps
        )

        results.append({
            'Season':       season,
            'Round':        rnd,
            'RaceName':     racename,
            'Team':         pairs_row['TeamB'],
            'LeadDriver':   d1b,
            'ObsStops':     str(obs_stops_b),
            'ObsCompounds': str(obs_compounds_b),
            'tp_low':       tp_low_b,
            'tp_high':      tp_high_b,
            'rationalised': tp_low_b is not None,
        })

    except Exception as e:
        print(f"\nERROR calibrating {season} R{rnd}: {e}")
        traceback.print_exc()

    return results


def load_master_by_race():
    in_path = os.path.join(DATA_DIR, 'master_laps.csv')
    buffer  = {}
    for chunk in pd.read_csv(in_path, chunksize=100_000, low_memory=False):
        for (season, rnd), grp in chunk.groupby(['Season', 'Round']):
            key = (int(season), int(rnd))
            if key not in buffer:
                buffer[key] = []
            buffer[key].append(grp)
    return {k: pd.concat(v, ignore_index=True) for k, v in buffer.items()}


if __name__ == '__main__':
    tyre_params    = pd.read_csv(os.path.join(DATA_DIR, 'tyre_params.csv'))
    pit_loss_df    = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
    circuit_params = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
    sc_prob_df     = pd.read_csv(os.path.join(DATA_DIR, 'sc_prob.csv'))
    pairs          = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
    wet_mults      = pd.read_csv(os.path.join(DATA_DIR, 'wet_multipliers.csv'))
    strategy_df    = pd.read_csv(os.path.join(DATA_DIR, 'master_strategy.csv'))

    if os.path.exists(OUTPUT_FILE):
        existing  = pd.read_csv(OUTPUT_FILE)
        done_keys = set(zip(existing['Season'], existing['Round'],
                            existing['Team']))
        all_results = [existing]
        print(f"Resuming — {len(done_keys)} race-team pairs already calibrated.")
    else:
        existing, done_keys, all_results = pd.DataFrame(), set(), []

    print("Loading master_laps.csv (chunked)...")
    race_dict = load_master_by_race()

    race_args = []
    for _, pairs_row in pairs.iterrows():
        season = int(pairs_row['Season'])
        rnd    = int(pairs_row['Round'])
        key_a  = (season, rnd, pairs_row['TeamA'])
        key_b  = (season, rnd, pairs_row['TeamB'])
        if key_a in done_keys and key_b in done_keys:
            continue
        race_laps = race_dict.get((season, rnd))
        if race_laps is None or len(race_laps) == 0:
            continue
        race_args.append((
            season, rnd, str(pairs_row['RaceName']),
            race_laps.copy(),
            tyre_params.copy(), pit_loss_df.copy(),
            circuit_params.copy(), sc_prob_df.copy(),
            wet_mults.copy(), pairs_row,
            strategy_df.copy()
        ))

    print(f"Calibrating {len(race_args)} race-team pairs using {N_WORKERS} workers.")

    try:
        if N_WORKERS > 1:
            with mp.Pool(processes=N_WORKERS) as pool:
                for race_results in tqdm(
                    pool.imap_unordered(calibrate_race, race_args),
                    total=len(race_args), desc='Calibrating'
                ):
                    if race_results:
                        all_results.append(pd.DataFrame(race_results))
                        pd.concat(all_results, ignore_index=True).to_csv(
                            OUTPUT_FILE, index=False)
        else:
            for args in tqdm(race_args, desc='Calibrating'):
                race_results = calibrate_race(args)
                if race_results:
                    all_results.append(pd.DataFrame(race_results))
                    pd.concat(all_results, ignore_index=True).to_csv(
                        OUTPUT_FILE, index=False)
    except KeyboardInterrupt:
        print("\nInterrupted. Saving partial results...")

    if all_results:
        final = pd.concat(all_results, ignore_index=True)
        final.to_csv(OUTPUT_FILE, index=False)
        total = len(final)
        rat   = final['rationalised'].sum()
        print(f"\nDone. {total} race-team pairs. "
              f"Rationalised: {rat} ({100*rat/max(total,1):.1f}%).")
