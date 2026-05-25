"""
models/dp_solver.py

Forward race simulation with cliff-aware pit decisions.

For a given TP value, simulates the entire race from lap 1 to lap N.
At each lap, decides whether to pit based on:
  1. ML-estimated cliff lap (ctx.cliff_lap_ml) if available
  2. Fallback to ctx.cliff_lap (from tyre_params) with sanity bounds
  3. Final fallback: 35% of race distance

Compound choice: always pit to the hardest UNUSED compound available.
Once all compounds have been used, no further pits are made unless the
mandatory two-compound rule requires one final stop.

This produces realistic 1-stop and 2-stop strategies.
"""
from models.race_state import RaceState, DriverState, Action
from models.race_context import RaceContext
from models.transition import transition, compute_terminal_reward

DRY = {'SOFT', 'MEDIUM', 'HARD', 'SUPERSOFT', 'ULTRASOFT', 'HYPERSOFT'}
CLIFF_BUFFER = 3


def _get_cliff(compound, ctx):
    """Return cliff lap for compound, using ML estimate if available."""
    # ML estimate first
    if compound in ctx.cliff_lap_ml and ctx.cliff_lap_ml[compound] > 0:
        return ctx.cliff_lap_ml[compound]
    # Fallback to tyre_params cliff with sanity
    cliff = ctx.cliff_lap.get(compound, None)
    if cliff is not None and 5 <= cliff <= 50:
        return cliff
    # Final fallback based on compound rank (hardest lasts longest)
    rank = ctx.compound_rank_map.get(compound, 2)
    defaults = {1: 30, 2: 22, 3: 15}  # hardest=30, middle=22, softest=15
    return defaults.get(rank, 22)


def _best_unused_compound(used_compounds, ctx):
    """
    Return the hardest unused dry compound available at this race.
    Returns None if all compounds have been used.
    """
    available = ctx.available_dry_compounds
    unused = [c for c in available if c not in used_compounds]
    if not unused:
        return None
    # Sort by rank ascending (rank 1 = hardest = use first)
    rank_map = ctx.compound_rank_map
    unused.sort(key=lambda c: rank_map.get(c, 99))
    return unused[0]


def _pit_decision(driver_state: DriverState, ctx: RaceContext,
                  laps_left: int) -> tuple:
    """
    Returns (should_pit: bool, target_compound: str).
    """
    compound  = driver_state.compound
    age       = driver_state.tyre_age
    used_dry  = driver_state.used_compounds & DRY

    # Find best unused compound
    best_unused = _best_unused_compound(used_dry, ctx)

    # Mandatory two-compound rule: must pit if race ends with <2 compounds used
    if laps_left <= 1 and len(used_dry) < 2:
        target = best_unused if best_unused else compound
        return True, target

    # If we've already used all available compounds, don't pit again
    # (no new compound to gain advantage from)
    if best_unused is None:
        return False, compound

    # Not enough laps left to benefit from a stop
    if laps_left <= 3:
        return False, compound

    # Cliff-aware: pit when approaching the cliff
    cliff = _get_cliff(compound, ctx)
    if age >= cliff - CLIFF_BUFFER:
        return True, best_unused

    return False, compound


def simulate_full_race(ctx: RaceContext, initial_state: RaceState,
                       initial_cum: dict,
                       d1b_schedule: dict, d2b_schedule: dict,
                       tp: float) -> tuple:
    """
    Simulate the entire race. Returns (pit_laps_d1a, pit_compounds_d1a).
    """
    state     = initial_state
    cum_times = dict(initial_cum)
    pit_laps, pit_compounds = [], []

    for lap in range(1, ctx.total_laps + 1):
        laps_left = ctx.total_laps - lap

        d1a_pit, d1a_cmp = _pit_decision(state.d1a, ctx, laps_left)
        d2a_pit, d2a_cmp = _pit_decision(state.d2a, ctx, laps_left)

        action = Action(
            d1a_pit, d1a_cmp if d1a_pit else state.d1a.compound,
            d2a_pit, d2a_cmp if d2a_pit else state.d2a.compound,
        )

        if d1a_pit:
            pit_laps.append(lap)
            pit_compounds.append(d1a_cmp)

        d1b_act = d1b_schedule.get(
            lap, Action(False, state.d1b.compound, False, state.d2b.compound))
        d2b_act = d2b_schedule.get(
            lap, Action(False, state.d2b.compound, False, state.d2b.compound))

        state, _ = transition(state, action, ctx, cum_times, tp,
                               d1b_act, d2b_act)

    return pit_laps, pit_compounds


def make_solver(ctx: RaceContext, initial_cum_times: dict,
                d1b_schedule: dict = None, d2b_schedule: dict = None):
    if d1b_schedule is None: d1b_schedule = {}
    if d2b_schedule is None: d2b_schedule = {}

    def simulate_strategy(initial_state: RaceState, tp: float) -> tuple:
        return simulate_full_race(
            ctx, initial_state, dict(initial_cum_times),
            d1b_schedule, d2b_schedule, tp)

    def optimal_action(state: RaceState, tp: float) -> Action:
        laps_left = ctx.total_laps - state.lap
        d1a_pit, d1a_cmp = _pit_decision(state.d1a, ctx, laps_left)
        d2a_pit, d2a_cmp = _pit_decision(state.d2a, ctx, laps_left)
        return Action(
            d1a_pit, d1a_cmp if d1a_pit else state.d1a.compound,
            d2a_pit, d2a_cmp if d2a_pit else state.d2a.compound,
        )

    def V_stub(state: RaceState, tp: float) -> float:
        return compute_terminal_reward(state, ctx, tp)

    def clear_cache(): pass

    return V_stub, simulate_strategy, clear_cache
