"""config.py — place in thesis_project/ root"""
import os

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'f1_cache')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
BASE_TABLE_DIR = os.path.join(os.path.dirname(__file__), 'base_table')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

SEASONS = list(range(2018, 2027))   # 2018 through 2026 inclusive

# Physics constants
FUEL_EFFECT_COEFF = 0.035           # seconds of lap time per kg of fuel
SC_PACE_FACTOR = 1.20               # SC laps are 20% slower than theoretical minimum

# Safety car pit loss under SC is circuit-specific but ~10-12s; we use 11s as default.
# Under VSC the full pit loss reduction applies for the entire VSC window.
SC_PIT_LOSS_REDUCTION = 11.0        # seconds saved vs normal pit loss under full SC

# Tyre degradation estimation
MIN_DEG_SAMPLE = 10                 # minimum clean laps to estimate degradation per compound

# Fuel load calculation
# FuelLoad(0) = κ × TotalLaps + 1.20 × 0.72
# The 1.20 buffer only applies to the mandatory post-race 1-litre fuel sample (≈0.72 kg)
POST_RACE_SAMPLE_KG = 0.72
FUEL_SAMPLE_BUFFER = 1.20

# API rate limiting — pause between session loads to avoid hitting the 500 calls/hr limit
# At 5 seconds per call, 500 calls = 2500 seconds ≈ 41 minutes per hour → safe.
# We use 6 seconds to be conservative.
API_DELAY_SECONDS = 6.0

# Q2 tyre rule: mandatory start on Q2 tyre applies for seasons up to and including 2021.
# The rule was dropped for the 2022 season onwards.
Q2_TYRE_RULE_LAST_SEASON = 2021

# VSC track status code
TRACK_STATUS_GREEN = '1'
TRACK_STATUS_YELLOW = '2'
TRACK_STATUS_SC = '4'
TRACK_STATUS_RED = '5'
TRACK_STATUS_VSC = '6'
TRACK_STATUS_VSC_ENDING = '7'

VALID_STRATEGY_STATUSES = {TRACK_STATUS_GREEN, TRACK_STATUS_YELLOW,
                            TRACK_STATUS_SC, TRACK_STATUS_VSC, TRACK_STATUS_VSC_ENDING}

DRY_COMPOUNDS = {'SOFT', 'MEDIUM', 'HARD'}
WET_COMPOUNDS = {'INTERMEDIATE', 'WET'}

# Points systems by season
POINTS_SYSTEMS = {
    # 2010 onwards (25-18-15...)
    **{y: {1:25,2:18,3:15,4:12,5:10,6:8,7:6,8:4,9:2,10:1}
       for y in range(2010, 2027)},
}

# Ensure output directories exist
for d in [CACHE_DIR, DATA_DIR, BASE_TABLE_DIR]:
    os.makedirs(d, exist_ok=True)
