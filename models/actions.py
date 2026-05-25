"""models/actions.py"""
from models.race_state import RaceState, Action
from models.race_context import RaceContext

DRY_COMPOUNDS = {'SOFT', 'MEDIUM', 'HARD'}


def get_valid_actions(state: RaceState, ctx: RaceContext) -> list:
    """
    Generate all valid joint actions for Team A's two cars at the current state.

    Enforces:
    - Mandatory two dry compound rule (only in fully dry races; suspended in wet races).
    - If the mandatory rule requires pitting, stay-out is not a valid action.
    - Compound choice restricted to compounds available at this race.
    """
    laps_left = ctx.total_laps - state.lap

    # Determine whether the mandatory two-compound rule applies.
    # Rule only applies in fully dry races (no wet compounds used by either driver yet).
    dry_race = not ctx.wet_compounds_available

    def must_pit(driver_state) -> bool:
        if not dry_race:
            return False
        used_dry = driver_state.used_compounds & DRY_COMPOUNDS
        return len(used_dry) < 2 and laps_left <= 1

    d1a_must = must_pit(state.d1a)
    d2a_must = must_pit(state.d2a)

    available = ctx.get_available_compounds(include_wet=ctx.wet_compounds_available)

    actions = []
    for d1a_pit in ([True] if d1a_must else [True, False]):
        d1a_compounds = available if d1a_pit else [state.d1a.compound]
        for d1a_c in d1a_compounds:
            for d2a_pit in ([True] if d2a_must else [True, False]):
                d2a_compounds = available if d2a_pit else [state.d2a.compound]
                for d2a_c in d2a_compounds:
                    actions.append(Action(d1a_pit, d1a_c, d2a_pit, d2a_c))
    return actions
