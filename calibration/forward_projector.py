"""
calibration/forward_projector.py

Projects expected finishing position and points for a driver from the
current lap to the end of the race, given a candidate strategy.

Uses the H&T lap time model for future laps:
    T(lap) = mu0 + alpha_t + beta(w) + g * fuel

Observed lap times are used for laps already driven (passed as background).

Position is tracked against the full 20-car field:
    - The 4 target drivers are simulated
    - The 16 background drivers keep their observed positions/times

Overtaking probability is applied each lap to determine whether a
faster driver can pass the car immediately ahead.
"""
import ast
import ast
import numpy as np
from typing import Dict, List, Optional, Tuple

from calibration.overtaking_model import p_overtake
from calibration.strategy_tracker import StrategySpec

# H&T model constants
DELTA   = 0.20   # fuel-on-wear sensitivity
F_CAP   = 100.0  # notional fuel capacity [kg]
MIN_STINT = 2


class ForwardProjector:
    """
    Projects race outcomes from current_lap to total_laps.

    Initialised once per race with the background field and model params.
    Called repeatedly with different (driver_state, strategy, tp) inputs.
    """

    def __init__(self,
                 total_laps:     int,
                 race_name:      str,
                 pit_loss:       float,
                 sc_pit_loss:    float,
                 mu0:            float,
                 alpha:          Dict[str, float],
                 d_by_rank:      Dict[int, float],
                 compound_rank:  Dict[str, int],
                 kappa:          float,
                 start_fuel:     float,
                 beta_fn,
                 g:              float,
                 background_cumtimes: Dict[str, float],
                 points_system:  Dict[int, int],
                 sc_laps:        set):
        """
        background_cumtimes: {driver_code: cumulative_race_time}
            for the 16 non-target drivers at the end of the race.
            Used to slot target drivers into the finishing order.
        sc_laps: set of lap numbers under SC/VSC
        """
        self.L            = total_laps
        self.race_name    = race_name
        self.pit_loss     = pit_loss
        self.sc_pit_loss  = sc_pit_loss
        self.mu0          = mu0
        self.alpha        = alpha
        self.d_by_rank    = d_by_rank
        self.compound_rank = compound_rank
        self.kappa        = kappa
        self.start_fuel   = start_fuel
        self.beta_fn      = beta_fn
        self.g            = g
        self.bg_cumtimes  = background_cumtimes
        self.points       = points_system
        self.sc_laps      = sc_laps

    def _laptime(self, compound: str, tyre_age: int,
                 lap: int, under_sc: bool) -> float:
        """H&T lap time for one lap."""
        if under_sc:
            return self.mu0 * 1.20  # SC pace

        rank  = self.compound_rank.get(compound, 2)
        d_t   = self.d_by_rank.get(rank, 1/30)
        fuel  = max(0.0, self.start_fuel - self.kappa * (lap - 1))
        w     = min(tyre_age * d_t * (1 + DELTA) ** (fuel / F_CAP), 1.0)
        beta  = max(0.0, float(self.beta_fn(w)))
        a_t   = self.alpha.get(compound, 0.0)
        return self.mu0 + a_t + beta + self.g * fuel

    def project(self,
                current_lap:    int,
                compound:       str,
                tyre_age:       int,
                strategy:       StrategySpec,
                stops_done:     int,
                gap_ahead:      float,
                car_ahead_compound: Optional[str],
                car_ahead_tyre_age: Optional[int],
                current_cumtime: float,
                earliest_next_pit: int = 0) -> Tuple[float, int]:
        """
        Project from current_lap to end of race under this strategy.

        earliest_next_pit: the earliest lap the next stop can happen.
            Set to current_lap+1 when evaluating stay-out option so the
            projector doesn't immediately pit at the start of the window.
        """
        cumtime   = current_cumtime
        w_        = tyre_age * self.d_by_rank.get(
                        self.compound_rank.get(compound, 2), 1/30)
        compound_ = compound
        tyre_age_ = tyre_age
        stops_done_ = stops_done
        n_stops   = strategy.n_stops

        for lap in range(current_lap, self.L + 1):
            under_sc = lap in self.sc_laps

            # Check if we should pit on this lap
            should_pit   = False
            new_compound = compound_

            if stops_done_ < n_stops:
                next_stop_idx = stops_done_
                lo, hi = strategy.stop_windows[next_stop_idx]
                opt_k  = strategy.stop_laps[next_stop_idx]
                target = strategy.compound_seq[next_stop_idx + 1]

                # Pit at optimal lap, but not before earliest_next_pit
                pit_lap = max(lo, min(hi, opt_k))
                pit_lap = max(pit_lap, earliest_next_pit)
                pit_lap = min(pit_lap, self.L - MIN_STINT)

                if lap >= pit_lap:
                    should_pit   = True
                    new_compound = target

            # Compute lap time
            lt = self._laptime(compound_, tyre_age_, lap, under_sc)

            if should_pit:
                pl = self.sc_pit_loss if under_sc else self.pit_loss
                lt += pl
                compound_ = new_compound
                tyre_age_ = 0
                stops_done_ += 1
            else:
                tyre_age_ += 1

            cumtime += lt

        # Determine finishing position against full 20-car field
        pos = self._finishing_position(cumtime)
        return cumtime, pos

    def _finishing_position(self, driver_cumtime: float) -> int:
        """
        Slot driver_cumtime into the background field to get position.
        """
        n_ahead = sum(1 for t in self.bg_cumtimes.values()
                      if t < driver_cumtime)
        return n_ahead + 1

    def points_for_pos(self, pos: int) -> int:
        return self.points.get(pos, 0)


def build_background_cumtimes(race_laps_df, target_drivers: List[str],
                               total_laps: int) -> Dict[str, float]:
    """
    Build cumulative race times for the 16 non-target drivers from
    observed lap times. Used as fixed background for position estimation.

    Drivers who DNF are given a large cumtime (999999) so they finish last.
    """
    bg = {}
    all_drivers = race_laps_df['Driver'].unique()
    non_target  = [d for d in all_drivers if d not in target_drivers]

    for drv in non_target:
        drv_laps = race_laps_df[race_laps_df['Driver'] == drv].copy()
        drv_laps = drv_laps.sort_values('LapNumber')
        lt_col   = 'LapTime_sec'
        if lt_col not in drv_laps.columns:
            bg[drv] = 999999.0
            continue
        lts = pd.to_numeric(drv_laps[lt_col], errors='coerce').fillna(999.0)
        bg[drv] = float(lts.sum())

    return bg


def build_sc_laps(circumstances_df, season: int, rnd: int) -> set:
    """
    Return set of lap numbers under SC or VSC for this race.

    master_circumstances.csv is a race-level summary with columns:
        SCLaps  : string repr of list, e.g. "[53.0, 54.0, 55.0]"
        VSCLaps : string repr of list, e.g. "[36.0, 37.0]"
    """
    if circumstances_df is None or len(circumstances_df) == 0:
        return set()

    race_circ = circumstances_df[
        (circumstances_df['Season'] == season) &
        (circumstances_df['Round']  == rnd)
    ]
    if len(race_circ) == 0:
        return set()

    row = race_circ.iloc[0]
    sc_laps = set()

    for col in ('SCLaps', 'VSCLaps'):
        val = row.get(col, '[]')
        if pd.isna(val) or str(val).strip() in ('', '[]', 'nan'):
            continue
        try:
            laps = ast.literal_eval(str(val))
            sc_laps.update(int(float(l)) for l in laps)
        except Exception:
            pass

    return sc_laps


# pandas needed for build_background_cumtimes
import pandas as pd
