"""models/race_context.py"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable


@dataclass
class RaceContext:
    # Race structure
    total_laps: int
    season: int
    race_name: str

    # Pit stop parameters
    pit_loss_sec: float
    sc_pit_loss_sec: float

    # Tyre parameters — fallback two-piece linear (used for wet compounds)
    base_pace: Dict[str, float]
    deg_pre: Dict[str, float]
    deg_post: Dict[str, float]
    cliff_lap: Dict[str, int]
    fuel_coeff: Dict[str, float]
    gap_coeff: Dict[str, float]

    # Wet tyre multipliers
    wet_pace_multiplier: float = 1.08
    wet_deg_multiplier: float = 1.20

    # Fuel parameters
    fuel_kappa: float = 1.8
    starting_fuel: float = 105.0

    # Safety car
    sc_prob: float = 0.05
    vsc_prob: float = 0.03
    sc_duration_rate: float = 0.20

    # Championship context
    driver_pts_delta: float = 0.0
    team_pts_delta: float = 0.0
    intra_team_delta: float = 0.0
    races_remaining: int = 0

    # Points system
    points_system: Dict[int, int] = field(default_factory=lambda: {
        1:25,2:18,3:15,4:12,5:10,6:8,7:6,8:4,9:2,10:1
    })

    # Available compounds
    available_dry_compounds: List[str] = field(
        default_factory=lambda: ['SOFT','MEDIUM','HARD'])
    wet_compounds_available: bool = False

    # Red flag
    red_flag_occurred: bool = False
    red_flag_lap: int = 0

    # ── ML tyre model integration ─────────────────────────────────────────────
    # compound_rank_map: compound_name -> rank (1=hardest, 2=medium, 3=softest)
    compound_rank_map: Dict[str, int] = field(default_factory=dict)

    # tyre_predictor_fn: callable(tyre_life, compound_rank, fuel_load_kg,
    #                              gap_for_reg) -> float (degradation residual)
    # Set to None to use fallback two-piece linear model.
    tyre_predictor_fn: Optional[Callable] = field(default=None)

    # cliff_lap_ml: compound_name -> estimated cliff lap from ML model
    # Used by dp_solver for pit timing decisions.
    cliff_lap_ml: Dict[str, int] = field(default_factory=dict)

    # team_strength_ratio and constructor_pos for ML predictor context
    team_strength_ratio: float = 0.5
    constructor_pos: int = 5
    wheel_era: int = 1        # 0=pre-2022 13-inch, 1=post-2022 18-inch

    def get_available_compounds(self, include_wet: bool = False) -> List[str]:
        compounds = list(self.available_dry_compounds)
        if include_wet and self.wet_compounds_available:
            compounds += ['INTERMEDIATE', 'WET']
        return compounds

    def get_cliff_lap(self, compound: str) -> int:
        """Return cliff lap, preferring ML estimate over two-piece linear."""
        if compound in self.cliff_lap_ml:
            return self.cliff_lap_ml[compound]
        return self.cliff_lap.get(compound, 25)
