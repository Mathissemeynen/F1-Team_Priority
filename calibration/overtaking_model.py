"""
calibration/overtaking_model.py

P(overtake this lap) as a function of pace delta and circuit type.

pace_delta = laptime(car_behind) - laptime(car_ahead)
Negative = car_behind is faster (wants to overtake).

P(overtake) = sigmoid(-k * (pace_delta - threshold)) * circuit_factor

Circuit types:
    street  : Monaco, Singapore, Baku, Las Vegas, Miami, Jeddah
    power   : Monza, Spa, Silverstone, Bahrain, Abu Dhabi
    balanced: everything else
"""
import numpy as np

# Circuits where overtaking is very hard regardless of pace
STREET_CIRCUITS = {
    'Monaco Grand Prix', 'Singapore Grand Prix', 'Azerbaijan Grand Prix',
    'Las Vegas Grand Prix', 'Miami Grand Prix', 'Saudi Arabian Grand Prix',
    'Baku City Circuit',
}

# Circuits with lots of DRS / long straights
POWER_CIRCUITS = {
    'Italian Grand Prix', 'Belgian Grand Prix', 'British Grand Prix',
    'Bahrain Grand Prix', 'Abu Dhabi Grand Prix', 'Austrian Grand Prix',
    'Canadian Grand Prix', 'Australian Grand Prix',
}

CIRCUIT_FACTORS = {
    'street':   0.10,
    'power':    1.40,
    'balanced': 1.00,
}

# Sigmoid parameters
K         = 2.0   # steepness
THRESHOLD = 1.5   # pace delta (s) at which P(overtake)=0.5 on balanced circuit


def circuit_type(race_name: str) -> str:
    if race_name in STREET_CIRCUITS:
        return 'street'
    if race_name in POWER_CIRCUITS:
        return 'power'
    return 'balanced'


def p_overtake(pace_delta: float, race_name: str) -> float:
    """
    Probability of overtaking the car ahead this lap.

    pace_delta: laptime(behind) - laptime(ahead)
                negative = behind car is faster
    race_name : circuit name for factor lookup
    """
    factor = CIRCUIT_FACTORS[circuit_type(race_name)]
    # P = sigmoid(-k * (pace_delta - (-THRESHOLD)))
    # = sigmoid(-k * (pace_delta + THRESHOLD))
    raw = 1.0 / (1.0 + np.exp(K * (pace_delta + THRESHOLD)))
    return float(np.clip(raw * factor, 0.0, 1.0))


def expected_position_change(pace_delta: float, race_name: str,
                              laps_remaining: int) -> float:
    """
    Expected number of positions gained (positive = move forward) over
    the remaining laps, assuming independent overtake attempts each lap.
    Caps at 1 position gained (we model one car-ahead at a time).
    """
    p = p_overtake(pace_delta, race_name)
    # Expected laps until overtake = geometric(p), capped at laps_remaining
    if p <= 0:
        return 0.0
    expected_laps = min(1.0 / p, laps_remaining)
    # Probability of overtaking within laps_remaining
    p_success = 1.0 - (1.0 - p) ** laps_remaining
    return p_success
