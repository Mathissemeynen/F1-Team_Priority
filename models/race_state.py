"""models/race_state.py"""
from dataclasses import dataclass
from typing import FrozenSet


@dataclass(frozen=True)
class DriverState:
    compound: str           # 'SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET'
    tyre_age: int           # laps on current set. 0 = just fitted this lap.
    position: int           # current race position (1 = lead)
    used_compounds: FrozenSet[str]  # frozenset of dry compound names used so far
    gap_to_ahead: float     # seconds to car immediately ahead (999.0 if leading)


@dataclass(frozen=True)
class RaceState:
    lap: int
    d1a: DriverState        # Team A lead driver
    d2a: DriverState        # Team A second driver
    d1b: DriverState        # Team B lead driver
    d2b: DriverState        # Team B second driver


@dataclass(frozen=True)
class Action:
    d1a_pit: bool
    d1a_compound: str       # new compound if pitting; current compound if staying out
    d2a_pit: bool
    d2a_compound: str
