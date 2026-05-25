"""models/transition.py"""
import numpy as np
from models.race_state import RaceState, DriverState, Action
from models.race_context import RaceContext

DRY_COMPOUNDS = {'SOFT', 'MEDIUM', 'HARD',
                 'SUPERSOFT', 'ULTRASOFT', 'HYPERSOFT'}
DIRTY_AIR_THRESHOLD = 1.5


def expected_lap_time(d: DriverState, ctx: RaceContext, lap: int,
                       pitting: bool, under_sc: bool = False,
                       under_vsc: bool = False) -> float:
    """
    Compute expected lap time for a driver at a given lap.

    Base pace from ctx.base_pace (race-specific, from observed early-stint
    lap times). Degradation from ctx.tyre_predictor_fn (ML model) if
    available, otherwise falls back to two-piece linear.
    """
    c = d.compound

    if under_sc:
        min_laptime = min(ctx.base_pace.values()) if ctx.base_pace else 80.0
        t = min_laptime * 1.20
        if pitting:
            t += ctx.sc_pit_loss_sec
        return t

    age       = d.tyre_age
    fuel_load = max(0.0, ctx.starting_fuel - ctx.fuel_kappa * (lap - 1))
    gap_reg   = min(d.gap_to_ahead if d.gap_to_ahead != 999.0 else 0.0, 5.0)

    # Wet / intermediate: always use two-piece linear with multipliers
    if c in ('WET', 'INTERMEDIATE'):
        base = ctx.base_pace.get('INTERMEDIATE',
               min(ctx.base_pace.values()) * 1.05 if ctx.base_pace else 90.0)
        if c == 'WET':
            base *= ctx.wet_pace_multiplier
        cliff = ctx.cliff_lap.get(c, 25)
        pre   = ctx.deg_pre.get(c, 0.08) * (ctx.wet_deg_multiplier if c == 'WET' else 1.0)
        post  = ctx.deg_post.get(c, 0.40) * (ctx.wet_deg_multiplier if c == 'WET' else 1.0)
        deg      = pre * min(age, cliff) + post * max(0, age - cliff)
        fuel_pen = ctx.fuel_coeff.get(c, 0.035) * fuel_load
        t = base + deg + fuel_pen
        if pitting:
            t += ctx.sc_pit_loss_sec if under_vsc else ctx.pit_loss_sec
        return t

    # Dry compound
    base = ctx.base_pace.get(c, 90.0)

    if ctx.tyre_predictor_fn is not None:
        # ML model: returns residual above stint median
        compound_rank = ctx.compound_rank_map.get(c, 2)
        deg = ctx.tyre_predictor_fn(
            tyre_life=age,
            compound_rank=compound_rank,
            fuel_load_kg=fuel_load,
            gap_for_reg=gap_reg,
        )
    else:
        # Fallback: two-piece linear
        cliff    = ctx.cliff_lap.get(c, 25)
        pre      = ctx.deg_pre.get(c, 0.05)
        post     = ctx.deg_post.get(c, 0.20)
        fuel_c   = ctx.fuel_coeff.get(c, 0.035)
        gap_c    = ctx.gap_coeff.get(c, 0.0)
        deg      = pre * min(age, cliff) + post * max(0, age - cliff)
        fuel_pen = fuel_c * fuel_load
        gap_pen  = gap_c * max(0.0, DIRTY_AIR_THRESHOLD - d.gap_to_ahead)
        deg     += fuel_pen + gap_pen

    t = base + deg
    if pitting:
        if under_vsc:
            t += max(0.0, ctx.pit_loss_sec - ctx.sc_pit_loss_sec)
        else:
            t += ctx.pit_loss_sec
    return t


def update_driver_tyre(d: DriverState, pitting: bool,
                       new_compound: str) -> DriverState:
    if pitting:
        used = frozenset(d.used_compounds |
                         (frozenset({new_compound}) & DRY_COMPOUNDS))
        return DriverState(new_compound, 0, d.position, used, 999.0)
    else:
        return DriverState(d.compound, d.tyre_age + 1,
                           d.position, d.used_compounds, d.gap_to_ahead)


def assign_positions(cum_times: dict) -> dict:
    sorted_drivers = sorted(cum_times.items(), key=lambda x: x[1])
    return {driver: pos + 1
            for pos, (driver, _) in enumerate(sorted_drivers)}


def update_gaps(positions: dict, cum_times: dict) -> dict:
    by_pos = sorted(positions.items(), key=lambda x: x[1])
    gaps = {}
    for i, (driver, pos) in enumerate(by_pos):
        if pos == 1:
            gaps[driver] = 999.0
        else:
            driver_ahead = by_pos[i - 1][0]
            gaps[driver] = cum_times[driver] - cum_times[driver_ahead]
    return gaps


def compute_terminal_reward(state: RaceState, ctx: RaceContext,
                             tp: float) -> float:
    ps = ctx.points_system
    p_d1a = ps.get(state.d1a.position, 0)
    p_d2a = ps.get(state.d2a.position, 0)
    p_d1b = ps.get(state.d1b.position, 0)
    p_d2b = ps.get(state.d2b.position, 0)
    constructors_delta = (p_d1a + p_d2a) - (p_d1b + p_d2b)
    drivers_delta = p_d1a - p_d1b
    return tp * constructors_delta + (1.0 - tp) * drivers_delta


def transition(state: RaceState, action: Action, ctx: RaceContext,
               cum_times: dict, tp: float,
               d1b_action: Action = None, d2b_action: Action = None,
               under_sc: bool = False, under_vsc: bool = False) -> tuple:
    if d1b_action is None:
        d1b_action = Action(False, state.d1b.compound, False, state.d2b.compound)
    if d2b_action is None:
        d2b_action = Action(False, state.d2b.compound, False, state.d2b.compound)

    t_d1a = expected_lap_time(state.d1a, ctx, state.lap,
                               action.d1a_pit, under_sc, under_vsc)
    t_d2a = expected_lap_time(state.d2a, ctx, state.lap,
                               action.d2a_pit, under_sc, under_vsc)
    t_d1b = expected_lap_time(state.d1b, ctx, state.lap,
                               d1b_action.d1a_pit, under_sc, under_vsc)
    t_d2b = expected_lap_time(state.d2b, ctx, state.lap,
                               d2b_action.d1a_pit, under_sc, under_vsc)

    cum_times['d1a'] = cum_times.get('d1a', 0.0) + t_d1a
    cum_times['d2a'] = cum_times.get('d2a', 0.0) + t_d2a
    cum_times['d1b'] = cum_times.get('d1b', 0.0) + t_d1b
    cum_times['d2b'] = cum_times.get('d2b', 0.0) + t_d2b

    positions = assign_positions(cum_times)
    gaps      = update_gaps(positions, cum_times)

    new_d1a_tyre = update_driver_tyre(state.d1a, action.d1a_pit, action.d1a_compound)
    new_d2a_tyre = update_driver_tyre(state.d2a, action.d2a_pit, action.d2a_compound)
    new_d1b_tyre = update_driver_tyre(state.d1b, d1b_action.d1a_pit, d1b_action.d1a_compound)
    new_d2b_tyre = update_driver_tyre(state.d2b, d2b_action.d1a_pit, d2b_action.d1a_compound)

    new_d1a = DriverState(new_d1a_tyre.compound, new_d1a_tyre.tyre_age,
                           positions['d1a'], new_d1a_tyre.used_compounds, gaps['d1a'])
    new_d2a = DriverState(new_d2a_tyre.compound, new_d2a_tyre.tyre_age,
                           positions['d2a'], new_d2a_tyre.used_compounds, gaps['d2a'])
    new_d1b = DriverState(new_d1b_tyre.compound, new_d1b_tyre.tyre_age,
                           positions['d1b'], new_d1b_tyre.used_compounds, gaps['d1b'])
    new_d2b = DriverState(new_d2b_tyre.compound, new_d2b_tyre.tyre_age,
                           positions['d2b'], new_d2b_tyre.used_compounds, gaps['d2b'])

    next_state = RaceState(state.lap + 1, new_d1a, new_d2a, new_d1b, new_d2b)
    reward = (compute_terminal_reward(next_state, ctx, tp)
              if state.lap >= ctx.total_laps else 0.0)
    return next_state, reward
