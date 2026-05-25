"""
calibration/strategy_tracker.py

Tracks which of a driver's 5 viable strategies are still reachable
given their pit history so far.

A strategy is reachable at lap n if:
1. The compound sequence used so far is a prefix of this strategy's sequence
2. Every stop made so far fell within this strategy's stop windows
3. There are enough laps remaining to complete the rest of the strategy
   with minimum stint lengths

Usage:
    tracker = StrategyTracker(viable_rows, total_laps)
    available = tracker.available(compound_history, stop_history, current_lap)
    tracker.record_stop(lap, compound)
"""
import ast
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

MIN_STINT = 2  # minimum laps per stint


@dataclass
class StrategySpec:
    idx:          int
    n_stops:      int
    compound_seq: List[str]   # e.g. ['ULTRASOFT', 'SOFT']
    stop_laps:    List[int]   # optimal stop laps
    stop_windows: List[Tuple[int, int]]  # (lo, hi) per stop
    expected_time: float
    observed_match: bool


def parse_strategies(viable_rows) -> List[StrategySpec]:
    """Parse viable strategy dataframe rows into StrategySpec objects."""
    specs = []
    for idx, row in enumerate(viable_rows):
        try:
            seq  = ast.literal_eval(str(row['CompoundSeq']))
            slap = ast.literal_eval(str(row['StopLaps']))
            wins = ast.literal_eval(str(row['StopWindows']))
            specs.append(StrategySpec(
                idx=idx,
                n_stops=int(row['NStops']),
                compound_seq=[str(c) for c in seq],
                stop_laps=[int(k) for k in slap],
                stop_windows=[(int(lo), int(hi)) for lo, hi in wins],
                expected_time=float(row['ExpectedTime']),
                observed_match=str(row.get('ObservedMatch', 'False')).lower() == 'true',
            ))
        except Exception as e:
            continue
    return specs


class StrategyTracker:
    """
    Tracks available strategy branches for one driver throughout the race.
    """

    def __init__(self, viable_rows: list, total_laps: int):
        self.specs       = parse_strategies(viable_rows)
        self.total_laps  = total_laps
        self.stop_history: List[Tuple[int, str]] = []  # (lap, compound)
        self.start_compound: Optional[str] = None

    def set_start(self, compound: str):
        self.start_compound = compound

    def record_stop(self, lap: int, compound: str):
        """Record that the driver pitted on this lap onto this compound."""
        self.stop_history.append((lap, compound))

    def _compound_history(self) -> List[str]:
        """Full compound sequence so far: [start] + [each pit compound]."""
        if self.start_compound is None:
            return []
        return [self.start_compound] + [c for _, c in self.stop_history]

    def available(self, current_lap: int) -> List[StrategySpec]:
        """
        Return strategies still reachable from current_lap given history.
        """
        compound_hist = self._compound_history()
        n_stops_done  = len(self.stop_history)
        available     = []

        for spec in self.specs:
            # Must have at least as many stops as already done
            if spec.n_stops < n_stops_done:
                continue

            # Compound prefix must match
            prefix = spec.compound_seq[:len(compound_hist)]
            if prefix != compound_hist:
                continue

            # All stops done so far must be within the strategy's windows
            ok = True
            for i, (lap, _) in enumerate(self.stop_history):
                if i >= len(spec.stop_windows):
                    ok = False
                    break
                lo, hi = spec.stop_windows[i]
                if not (lo <= lap <= hi):
                    ok = False
                    break
            if not ok:
                continue

            # Remaining stops must be feasible given laps remaining
            # Next stop must be at least MIN_STINT laps away
            # Last stint must be at least MIN_STINT laps
            if spec.n_stops > n_stops_done:
                next_stop_window = spec.stop_windows[n_stops_done]
                # Next stop must be achievable (window hasn't fully passed)
                if next_stop_window[1] < current_lap:
                    continue
                # Last stop must leave enough laps to finish
                last_window_hi = spec.stop_windows[-1][1]
                if self.total_laps - last_window_hi < MIN_STINT:
                    continue

            available.append(spec)

        return available

    def current_strategy_type(self, current_lap: int) -> Optional[StrategySpec]:
        """Return the observed-match strategy if still available."""
        avail = self.available(current_lap)
        obs = [s for s in avail if s.observed_match]
        return obs[0] if obs else (avail[0] if avail else None)

    def next_pit_options(self, current_lap: int,
                         current_compound: str) -> List[Tuple[int, str]]:
        """
        For each available strategy with more stops remaining,
        return (earliest_stop_lap, target_compound) pairs.
        Earliest stop = max(current_lap+1, window_lo).
        """
        n_stops_done = len(self.stop_history)
        options = set()
        for spec in self.available(current_lap):
            if spec.n_stops <= n_stops_done:
                continue
            next_idx = n_stops_done
            lo, hi   = spec.stop_windows[next_idx]
            target_c = spec.compound_seq[next_idx + 1]
            earliest = max(current_lap + 1, lo)
            if earliest <= hi and earliest < self.total_laps - MIN_STINT:
                options.add((earliest, target_compound := target_c))
        return list(options)
