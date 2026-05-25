"""
calibration/race_simulator.py

Core race simulation loop for ISTP calibration.

For a given (TP_A, TP_B) pair, simulates the race lap by lap.
At each lap, drivers decide sequentially in track position order.
Each decision is the action that maximises expected Z to end of race.

Z_team(TP) = TP * [(pts_d1 + pts_d2)_own - (pts_d1 + pts_d2)_opp]
           + (1-TP) * [pts_d1_own - pts_d1_opp]

Returns observed pit stop laps and compounds for d1a and d1b,
which are compared to the actual observed strategies.
"""
import ast
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set

from calibration.strategy_tracker import StrategyTracker, StrategySpec, parse_strategies
from calibration.forward_projector import ForwardProjector, build_background_cumtimes, build_sc_laps
from calibration.overtaking_model import p_overtake


# ── Driver state ──────────────────────────────────────────────────────────────

@dataclass
class SimDriverState:
    code:           str
    team:           str            # 'A' or 'B'
    role:           str            # 'lead' or 'second'
    compound:       str
    tyre_age:       int
    position:       int
    gap_ahead:      float          # seconds (999 if P1)
    gap_behind:     float
    cumtime:        float
    stops_done:     int
    stop_laps:      List[int]      = field(default_factory=list)
    stop_compounds: List[str]      = field(default_factory=list)
    tracker:        Optional[StrategyTracker] = field(default=None, repr=False)
    retired:        bool           = False


# ── Simulator ─────────────────────────────────────────────────────────────────

class RaceSimulator:

    def __init__(self,
                 season:         int,
                 rnd:            int,
                 total_laps:     int,
                 race_name:      str,
                 race_laps_df:   pd.DataFrame,
                 circumstances_df: pd.DataFrame,
                 viable_a:       dict,   # {driver_code: list of viable rows}
                 viable_b:       dict,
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
                 points_system:  Dict[int, int],
                 d1a: str, d2a: str, d1b: str, d2b: str):

        self.season      = season
        self.rnd         = rnd
        self.L           = total_laps
        self.race_name   = race_name
        self.laps_df     = race_laps_df
        self.points_sys  = points_system
        self.d1a_code    = d1a
        self.d2a_code    = d2a
        self.d1b_code    = d1b
        self.d2b_code    = d2b

        target_drivers = [d for d in [d1a, d2a, d1b, d2b]
                          if d and d != 'nan']
        self.sc_laps = build_sc_laps(circumstances_df, season, rnd)

        # Build background cumtimes for position estimation
        self.bg_cumtimes = build_background_cumtimes(
            race_laps_df, target_drivers, total_laps)

        # Forward projector (shared across all decisions)
        self.projector = ForwardProjector(
            total_laps=total_laps, race_name=race_name,
            pit_loss=pit_loss, sc_pit_loss=sc_pit_loss,
            mu0=mu0, alpha=alpha, d_by_rank=d_by_rank,
            compound_rank=compound_rank, kappa=kappa,
            start_fuel=start_fuel, beta_fn=beta_fn, g=g,
            background_cumtimes=self.bg_cumtimes,
            points_system=points_system, sc_laps=self.sc_laps)

        # Strategy trackers per driver
        self.trackers = {}
        for code, rows in {**viable_a, **viable_b}.items():
            if code and code != 'nan':
                self.trackers[code] = StrategyTracker(rows, total_laps)

        # Store viable rows for initialisation
        self.viable_a = viable_a
        self.viable_b = viable_b
        self.pit_loss    = pit_loss
        self.sc_pit_loss = sc_pit_loss
        self.alpha       = alpha
        self.d_by_rank   = d_by_rank
        self.compound_rank = compound_rank
        self.kappa       = kappa
        self.start_fuel  = start_fuel
        self.beta_fn     = beta_fn
        self.g           = g
        self.mu0         = mu0

    def _get_lap1_state(self, driver_code: str, team: str,
                         role: str) -> SimDriverState:
        """Initialise driver state from observed lap 1 data."""
        drv_laps = self.laps_df[
            self.laps_df['Driver'] == driver_code
        ].sort_values('LapNumber')

        if len(drv_laps) == 0:
            return SimDriverState(
                code=driver_code, team=team, role=role,
                compound='SOFT', tyre_age=0, position=10,
                gap_ahead=999.0, gap_behind=5.0, cumtime=0.0,
                stops_done=0, retired=True)

        lap1 = drv_laps.iloc[0]
        compound = str(lap1.get('Compound', 'SOFT'))
        tyre_age = int(pd.to_numeric(lap1.get('TyreLife', 0),
                                     errors='coerce') or 0)
        position = int(pd.to_numeric(lap1.get('Position', 10),
                                     errors='coerce') or 10)
        gap      = float(pd.to_numeric(lap1.get('GapToAhead_sec', 999),
                                       errors='coerce') or 999.0)
        cumtime  = float(pd.to_numeric(lap1.get('LapTime_sec', 90),
                                       errors='coerce') or 90.0)

        tracker = self.trackers.get(driver_code)
        if tracker:
            tracker.set_start(compound)

        return SimDriverState(
            code=driver_code, team=team, role=role,
            compound=compound, tyre_age=tyre_age,
            position=position, gap_ahead=gap, gap_behind=5.0,
            cumtime=cumtime, stops_done=0, tracker=tracker)

    def _laptime_ht(self, compound: str, tyre_age: int,
                    lap: int, under_sc: bool) -> float:
        """H&T lap time for current lap in simulation."""
        if under_sc:
            return self.mu0 * 1.20
        from calibration.forward_projector import DELTA, F_CAP
        rank  = self.compound_rank.get(compound, 2)
        d_t   = self.d_by_rank.get(rank, 1/30)
        fuel  = max(0.0, self.start_fuel - self.kappa * (lap - 1))
        w     = min(tyre_age * d_t * (1 + DELTA) ** (fuel / F_CAP), 1.0)
        beta  = max(0.0, float(self.beta_fn(w)))
        a_t   = self.alpha.get(compound, 0.0)
        return self.mu0 + a_t + beta + self.g * fuel

    def _expected_z(self, driver: SimDriverState,
                    strategy: StrategySpec,
                    lap: int,
                    tp: float,
                    teammate: SimDriverState,
                    opp_lead: SimDriverState,
                    opp_second: SimDriverState,
                    pit_this_lap: bool,
                    new_compound: str) -> float:
        """
        Compute expected Z for this team if driver follows this strategy
        from current lap, pitting now if pit_this_lap=True.

        Projects finishing cumtimes for all four target drivers, ranks them
        against the background field, then computes Z from the resulting points.
        """
        compound_after = new_compound if pit_this_lap else driver.compound
        tyre_age_after = 0 if pit_this_lap else driver.tyre_age
        stops_after    = driver.stops_done + (1 if pit_this_lap else 0)
        pl = (self.sc_pit_loss if lap in self.sc_laps else self.pit_loss)
        lt_this_lap = self._laptime_ht(driver.compound, driver.tyre_age,
                                        lap, lap in self.sc_laps)
        cumtime_after = driver.cumtime + lt_this_lap + (pl if pit_this_lap else 0)

        # Project this driver's final cumtime
        ct_driver, _ = self.projector.project(
            current_lap=lap + 1,
            compound=compound_after,
            tyre_age=tyre_age_after,
            strategy=strategy,
            stops_done=stops_after,
            gap_ahead=driver.gap_ahead,
            car_ahead_compound=None,
            car_ahead_tyre_age=None,
            current_cumtime=cumtime_after,
            earliest_next_pit=lap + 2 if not pit_this_lap else 0)

        # Project teammate's final cumtime using their best available strategy
        tm_strategy = None
        if teammate.tracker:
            avail = teammate.tracker.available(lap)
            if avail:
                tm_strategy = avail[0]
        if tm_strategy and not teammate.retired:
            ct_tm, _ = self.projector.project(
                current_lap=lap + 1,
                compound=teammate.compound,
                tyre_age=teammate.tyre_age,
                strategy=tm_strategy,
                stops_done=teammate.stops_done,
                gap_ahead=teammate.gap_ahead,
                car_ahead_compound=None,
                car_ahead_tyre_age=None,
                current_cumtime=teammate.cumtime,
                earliest_next_pit=lap + 2)
        else:
            ct_tm = teammate.cumtime + (self.L - lap + 1) * self.projector.mu0 * 1.5

        # Project opponent lead driver's final cumtime
        opp_l_strategy = None
        if opp_lead.tracker:
            avail = opp_lead.tracker.available(lap)
            if avail:
                opp_l_strategy = avail[0]
        if opp_l_strategy and not opp_lead.retired:
            ct_opp_l, _ = self.projector.project(
                current_lap=lap + 1,
                compound=opp_lead.compound,
                tyre_age=opp_lead.tyre_age,
                strategy=opp_l_strategy,
                stops_done=opp_lead.stops_done,
                gap_ahead=opp_lead.gap_ahead,
                car_ahead_compound=None,
                car_ahead_tyre_age=None,
                current_cumtime=opp_lead.cumtime,
                earliest_next_pit=lap + 2)
        else:
            ct_opp_l = opp_lead.cumtime + (self.L - lap + 1) * self.projector.mu0 * 1.5

        # Project opponent second driver
        opp_s_strategy = None
        if opp_second.tracker:
            avail = opp_second.tracker.available(lap)
            if avail:
                opp_s_strategy = avail[0]
        if opp_s_strategy and not opp_second.retired:
            ct_opp_s, _ = self.projector.project(
                current_lap=lap + 1,
                compound=opp_second.compound,
                tyre_age=opp_second.tyre_age,
                strategy=opp_s_strategy,
                stops_done=opp_second.stops_done,
                gap_ahead=opp_second.gap_ahead,
                car_ahead_compound=None,
                car_ahead_tyre_age=None,
                current_cumtime=opp_second.cumtime,
                earliest_next_pit=lap + 2)
        else:
            ct_opp_s = opp_second.cumtime + (self.L - lap + 1) * self.projector.mu0 * 1.5

        # Rank all four target drivers against background field
        def finish_pos(cumtime):
            n_bg_ahead = sum(1 for t in self.projector.bg_cumtimes.values()
                             if t < cumtime)
            n_target_ahead = sum(1 for t in [ct_driver, ct_tm, ct_opp_l, ct_opp_s]
                                 if t < cumtime)
            return n_bg_ahead + n_target_ahead + 1

        pos_driver  = finish_pos(ct_driver)
        pos_tm      = finish_pos(ct_tm)
        pos_opp_l   = finish_pos(ct_opp_l)
        pos_opp_s   = finish_pos(ct_opp_s)

        pts_d  = self.points_sys.get(min(pos_driver, 20), 0)
        pts_tm = self.points_sys.get(min(pos_tm, 20), 0)
        pts_ol = self.points_sys.get(min(pos_opp_l, 20), 0)
        pts_os = self.points_sys.get(min(pos_opp_s, 20), 0)

        constructors_delta = (pts_d + pts_tm) - (pts_ol + pts_os)
        drivers_delta      =  pts_d - pts_ol

        return tp * constructors_delta + (1.0 - tp) * drivers_delta

    def _decide(self, driver: SimDriverState, lap: int, tp: float,
                teammate: SimDriverState,
                opp_lead: SimDriverState,
                opp_second: SimDriverState) -> Tuple[bool, str]:
        """
        Choose optimal action for driver at this lap under TP.
        Returns (pit_this_lap, target_compound).
        """
        if driver.retired or driver.tracker is None:
            return False, driver.compound

        available = driver.tracker.available(lap)
        if not available:
            return False, driver.compound

        n_stops_done = driver.stops_done
        laps_left    = self.L - lap

        best_z    = float('-inf')
        best_pit  = False
        best_comp = driver.compound

        for spec in available:
            # Option A: stay out (if still within this strategy)
            z_stay = self._expected_z(driver, spec, lap, tp,
                                      teammate, opp_lead, opp_second,
                                      pit_this_lap=False,
                                      new_compound=driver.compound)
            if z_stay > best_z:
                best_z    = z_stay
                best_pit  = False
                best_comp = driver.compound

            # Option B: pit now (if this strategy has stops remaining
            # and we're within the next stop window)
            if spec.n_stops > n_stops_done:
                next_idx = n_stops_done
                lo, hi   = spec.stop_windows[next_idx]
                target   = spec.compound_seq[next_idx + 1]
                if lo <= lap <= hi and laps_left > 2:
                    z_pit = self._expected_z(driver, spec, lap, tp,
                                             teammate, opp_lead, opp_second,
                                             pit_this_lap=True,
                                             new_compound=target)
                    if z_pit > best_z:
                        best_z    = z_pit
                        best_pit  = True
                        best_comp = target

        return best_pit, best_comp

    def _apply_decision(self, driver: SimDriverState,
                        pit: bool, compound: str, lap: int):
        """Apply pit decision, update driver state."""
        under_sc = lap in self.sc_laps
        lt = self._laptime_ht(driver.compound, driver.tyre_age,
                               lap, under_sc)
        if pit:
            pl = self.sc_pit_loss if under_sc else self.pit_loss
            driver.cumtime  += lt + pl
            driver.stop_laps.append(lap)
            driver.stop_compounds.append(compound)
            driver.compound  = compound
            driver.tyre_age  = 0
            driver.stops_done += 1
            if driver.tracker:
                driver.tracker.record_stop(lap, compound)
        else:
            driver.cumtime += lt
            driver.tyre_age += 1

    def _update_positions(self, drivers: List[SimDriverState]):
        """
        Update positions of all four target drivers by merging their
        cumtimes with the background field.
        """
        for d in drivers:
            if d.retired:
                d.position = 20
                continue
            n_ahead = sum(1 for t in self.bg_cumtimes.values()
                          if t < d.cumtime)
            # Also count target drivers ahead
            for other in drivers:
                if other.code != d.code and not other.retired:
                    if other.cumtime < d.cumtime:
                        n_ahead += 1
            d.position = min(n_ahead + 1, 20)

    def _update_gaps(self, drivers: List[SimDriverState]):
        """Update gap_ahead for each driver based on current positions."""
        by_pos = sorted([d for d in drivers if not d.retired],
                        key=lambda d: d.position)
        for i, d in enumerate(by_pos):
            if i == 0:
                d.gap_ahead = 999.0
            else:
                ahead = by_pos[i - 1]
                d.gap_ahead = max(0.0, d.cumtime - ahead.cumtime)

    def simulate(self, tp_a: float, tp_b: float) -> Dict:
        """
        Run full race simulation under (tp_a, tp_b).

        Returns dict with simulated pit sequences for all four drivers
        and their final positions.
        """
        # Reset trackers
        for code, tracker in self.trackers.items():
            tracker.stop_history = []

        # Initialise driver states
        d1a = self._get_lap1_state(self.d1a_code, 'A', 'lead')
        d2a = self._get_lap1_state(self.d2a_code, 'A', 'second')
        d1b = self._get_lap1_state(self.d1b_code, 'B', 'lead')
        d2b = self._get_lap1_state(self.d2b_code, 'B', 'second')
        all_drivers = [d for d in [d1a, d2a, d1b, d2b]
                       if not d.retired]

        self._update_positions(all_drivers)
        self._update_gaps(all_drivers)

        for lap in range(2, self.L + 1):
            # Sort by position: P1 decides first
            ordered = sorted(all_drivers,
                             key=lambda d: d.position)

            for driver in ordered:
                if driver.retired:
                    continue
                # Determine TP and opponents for this driver
                if driver.team == 'A':
                    tp       = tp_a
                    teammate = d2a if driver.role == 'lead' else d1a
                    opp_lead = d1b
                    opp_sec  = d2b
                else:
                    tp       = tp_b
                    teammate = d2b if driver.role == 'lead' else d1b
                    opp_lead = d1a
                    opp_sec  = d2a

                pit, compound = self._decide(
                    driver, lap, tp, teammate, opp_lead, opp_sec)
                self._apply_decision(driver, pit, compound, lap)

            self._update_positions(all_drivers)
            self._update_gaps(all_drivers)

        return {
            'd1a': {'stops': d1a.stop_laps, 'compounds': d1a.stop_compounds,
                    'position': d1a.position},
            'd2a': {'stops': d2a.stop_laps, 'compounds': d2a.stop_compounds,
                    'position': d2a.position},
            'd1b': {'stops': d1b.stop_laps, 'compounds': d1b.stop_compounds,
                    'position': d1b.position},
            'd2b': {'stops': d2b.stop_laps, 'compounds': d2b.stop_compounds,
                    'position': d2b.position},
        }
