"""
models/tyre_predictor.py

Loads the trained LightGBM tyre model and exposes two interfaces:

1. predict_degradation_increment(tyre_life, compound_rank, track_layout,
       wheel_era, stint_number, fuel_load_kg, gap_for_reg,
       team_strength_ratio, constructor_pos, models_dir)
   -> float: predicted seconds ABOVE the stint median pace.
      This is the degradation penalty at this tyre age.

2. predict_cliff_lap(compound_rank, track_layout, wheel_era,
       team_strength_ratio, constructor_pos, models_dir)
   -> int: estimated lap at which degradation accelerates sharply.
      Found by locating the inflection point in the predicted curve.

The caller (transition.py) uses (1) to compute lap time.
The caller (dp_solver.py) uses (2) to decide when to pit.
"""
import os, pickle
import numpy as np
import pandas as pd

_bundle = None
_bundle_path = None

def _load(models_dir: str):
    global _bundle, _bundle_path
    path = os.path.join(models_dir, 'tyre_model.pkl')
    if _bundle is None or path != _bundle_path:
        with open(path, 'rb') as f:
            _bundle = pickle.load(f)
        _bundle_path = path
    return _bundle

def _make_df(tyre_life, compound_rank, track_layout, wheel_era,
             stint_number, fuel_load_kg, gap_for_reg,
             team_strength_ratio, constructor_pos):
    return pd.DataFrame({
        'TyreLife':           [float(tyre_life)],
        'CompoundRank':       [float(compound_rank)],
        'WheelEra':           [int(wheel_era)],
        'StintNumber':        [int(min(stint_number, 3))],
        'FuelLoad_kg':        [float(fuel_load_kg)],
        'GapForReg':          [float(min(gap_for_reg, 5.0))],
        'TeamStrengthRatio':  [float(team_strength_ratio)],
        'ConstructorPos':     [int(constructor_pos)],
        'TrackLayout':        pd.Categorical([str(track_layout)]),
    })

def predict_degradation_increment(
        tyre_life: float, compound_rank: int, track_layout: str,
        wheel_era: int, stint_number: int, fuel_load_kg: float,
        gap_for_reg: float, team_strength_ratio: float,
        constructor_pos: int, models_dir: str) -> float:
    """
    Returns predicted residual lap time (seconds above stint median).
    Positive = slower than median, negative = faster (e.g. fresh tyre).
    """
    b = _load(models_dir)
    df = _make_df(tyre_life, compound_rank, track_layout, wheel_era,
                  stint_number, fuel_load_kg, gap_for_reg,
                  team_strength_ratio, constructor_pos)
    return float(b['lgb_model'].predict(df)[0])

def predict_cliff_lap(
        compound_rank: int, track_layout: str, wheel_era: int,
        team_strength_ratio: float, constructor_pos: int,
        total_laps: int, models_dir: str,
        stint_number: int = 1, fuel_load_kg: float = 50.0,
        gap_for_reg: float = 0.0) -> int:
    """
    Estimate the cliff lap by scanning degradation predictions from age 1
    to min(total_laps, 50) and finding where the rate of increase jumps.

    Returns the lap age at which the second derivative of predicted
    degradation is maximised — i.e. where the curve bends upward fastest.
    Falls back to 25 if no clear cliff is found.
    """
    b = _load(models_dir)
    max_age = min(total_laps, 50)
    ages = np.arange(1, max_age + 1, dtype=float)

    rows = []
    for age in ages:
        rows.append(_make_df(age, compound_rank, track_layout, wheel_era,
                             stint_number, fuel_load_kg, gap_for_reg,
                             team_strength_ratio, constructor_pos))
    batch = pd.concat(rows, ignore_index=True)
    preds = b['lgb_model'].predict(batch)

    # Second derivative of the predicted degradation curve
    d2 = np.diff(preds, n=2)
    if len(d2) == 0 or d2.max() <= 0:
        return 25  # default

    cliff_idx = int(np.argmax(d2)) + 2  # +2 because diff reduces length by 2
    cliff_age  = int(ages[cliff_idx])

    # Sanity bounds per compound rank
    # rank 1 = hard (lasts longest), rank 3 = soft (cliffs earliest)
    cliff_mins = {1: 15, 2: 10, 3: 6}
    cliff_maxs = {1: 45, 2: 35, 3: 25}
    cliff_age = max(cliff_age, cliff_mins.get(compound_rank, 8))
    cliff_age = min(cliff_age, cliff_maxs.get(compound_rank, 40))

    return cliff_age
