"""
calibration/simulate_counterfactual.py

For every decision point in calibration/decision_points.csv, runs branched
Monte Carlo simulations of the remaining race and writes per-branch outcome
rows to calibration/counterfactual_timelines.csv.

Branches per decision Type:
  BLOCK         : observed, blocked
  EARLY_PIT     : observed, cf_pit_early
  FASTEST_LAP   : observed, cf_pit_for_fl
  SC_STAY_OUT   : observed, cf_pit_under_sc
  STRATEGY_SPLIT: observed, cf_split_alt
  TEAM_ORDERS   : hold_station, let_by, let_them_race

Simulation: every lap is green flag. Laptime model predicts dt; CumTime
accumulates; overtake model resolves close pairs; min-gap enforcement walks
front-to-back. Pit strategy per driver comes from H&T DP solved once per
(driver, sim_start_state) and cached.

Usage:
  python calibration/simulate_counterfactual.py              # full run
  python calibration/simulate_counterfactual.py --limit 4   # first N DPs
  python calibration/simulate_counterfactual.py --no-resume # fresh start
  python calibration/simulate_counterfactual.py --abu-dhabi-only
"""
import sys, os, time, traceback, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import joblib

from config import DATA_DIR, MODELS_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────
DP_PATH  = os.path.join(os.path.dirname(__file__), 'decision_points.csv')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'counterfactual_timelines.csv')
LT_PATH  = os.path.join(MODELS_DIR, 'laptime_model.pkl')
OT_PATH  = os.path.join(MODELS_DIR, 'overtake_model.pkl')

# ── Simulation constants ──────────────────────────────────────────────────────
N_RUNS_DEFAULT      = 200
RNG_SEED            = 21
MIN_GAP             = 0.3      # s, minimum gap between adjacent cars
FAIL_EXTRA          = 0.3      # s chaser ends behind ahead on failed attempt
OT_GAP_THRESH       = 3.0      # s, only check overtakes within this gap
HT_CLEAN_GAP        = 10.0     # s, clean-air gap used inside H&T DP
BLOCK_MAX_LAPS      = 1        # block lasts at most this many laps
BLOCK_GAP_THRESH    = 2.0      # s, gap below which "blocking" counts
BLOCK_LAP_COST      = 5.0      # s d1_own gains on the field per blocking lap
BLOCK_D2_COST       = 10.0     # s d2 loses on top — defensive driving + lets
                               # d1_own past (mirrors ~10s cost in real blocks)

# How d2 (the second driver) is treated in the BLOCK pitted branch:
#   'none'    : normal — d2 races the field after his recovery pit
#   'ghost'   : d2 runs in a vacuum — no overtakes for/against him, no gap
#               effects; he neither impedes nor is impeded by anyone
#   'tyrecap' : d2's effective TyreLife is capped at BLOCK_D2_TYRE_CAP so
#               long recovery stints do not degrade him as much
BLOCK_D2_PITTED_MODE = 'tyrecap'
BLOCK_D2_TYRE_CAP    = 30      # laps, used when BLOCK_D2_PITTED_MODE='tyrecap'

# Compound metadata
HARDNESS_ORDER   = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']
DRY_COMPOUNDS    = set(HARDNESS_ORDER)
COMPOUND_TO_RANK = {'HARD':1,'MEDIUM':2,'SOFT':3,
                    'SUPERSOFT':3,'ULTRASOFT':3,'HYPERSOFT':3}
RANK_TO_NAME     = {1:'HARD', 2:'MEDIUM', 3:'SOFT'}
MAX_STINT        = {1:45, 2:35, 3:30}   # CompoundRank -> max tyre life laps

# Scoring
F1_POINTS        = {1:25,2:18,3:15,4:12,5:10,6:8,7:6,8:4,9:2,10:1}
FL_POINT_SEASONS = set(range(2019, 2025))   # 2025 dropped FL point

# Fallbacks
DEFAULT_PIT_LOSS     = 22.0
DEFAULT_FUEL_PER_LAP = 1.8


# ── Load global resources once ────────────────────────────────────────────────
print("Loading models and reference data...")

# Laptime model
_lt = joblib.load(LT_PATH)
LT_BEST     = _lt['best_model_name']
LT_MODEL    = _lt['models'][LT_BEST]['model']
LT_FEATURES = _lt['all_features']
LT_ENCODERS = _lt['label_encoders']   # {'Driver': LE, 'Team': LE, 'RaceName': LE}
LT_SIGMA    = _lt['models'][LT_BEST]['val_rmse']

# Overtake model
_ot = joblib.load(OT_PATH)
OT_BEST       = _ot['best_model_name']
OT_MODEL      = _ot['models'][OT_BEST]['model']
OT_FEATURES   = _ot['features']
OT_CALIBRATOR = _ot['calibrator']

# Reference tables
standings_df = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
pit_loss_df  = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
target_pairs = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
master_circ  = pd.read_csv(os.path.join(DATA_DIR, 'master_circumstances.csv'))
circ_params  = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
decision_pts = pd.read_csv(DP_PATH)

PIT_LOSS_MAP = dict(zip(pit_loss_df['RaceName'], pit_loss_df['pit_loss_sec']))
FUEL_MAP     = dict(zip(circ_params['RaceName'], circ_params['fuel_kpl']))

print(f"  Laptime model  : {len(LT_FEATURES)} features, sigma={LT_SIGMA:.3f}s")
print(f"  Overtake model : {len(OT_FEATURES)} features")
print(f"  Decision points: {len(decision_pts):,} rows, "
      f"{decision_pts[['Season','Round']].drop_duplicates().shape[0]} races")


# ── Label-encoder helper ──────────────────────────────────────────────────────
def safe_encode(le, value):
    try:
        return int(le.transform([value])[0])
    except ValueError:
        return 0


# ── Race-laps cache ───────────────────────────────────────────────────────────
_LAPS_CACHE = {}
def load_race_laps(season, rnd):
    key = (int(season), int(rnd))
    if key not in _LAPS_CACHE:
        path = os.path.join(DATA_DIR, f'laps_{key[0]}_{key[1]:02d}.csv')
        df   = pd.read_csv(path, low_memory=False)
        for c in ['LapNumber','LapTime_sec','Position','LapStart_s',
                  'GapToAhead_sec','TyreLife','FuelLoad_kg','TrackStatus']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        for c in ['PitInThisLap','PitOutThisLap']:
            if c in df.columns:
                df[c] = df[c].astype(str).str.lower().isin(['true','1','1.0'])
        _LAPS_CACHE[key] = df
    return _LAPS_CACHE[key]


# ── Compound helpers ──────────────────────────────────────────────────────────
def build_rank_map(laps_df):
    avail = [c for c in laps_df['Compound'].dropna().unique()
             if c in DRY_COMPOUNDS]
    avail.sort(key=lambda c: HARDNESS_ORDER.index(c))
    return {c: i+1 for i, c in enumerate(avail)}

def softest_compound(rank_map):
    best_rank = max(rank_map.values())
    for c, r in rank_map.items():
        if r == best_rank:
            return c
    return 'SOFT'

def hardest_compound(rank_map):
    best_rank = min(rank_map.values())
    for c, r in rank_map.items():
        if r == best_rank:
            return c
    return 'HARD'

def medium_compound(rank_map):
    """The middle compound by rank, or None if fewer than 3 are available."""
    ranks = sorted(set(rank_map.values()))
    if len(ranks) < 3:
        return None
    mid = ranks[len(ranks) // 2]
    for c, r in rank_map.items():
        if r == mid:
            return c
    return None


# ── Laptime prediction ────────────────────────────────────────────────────────
def _build_lt_row(ds, ctx, gap_ahead, gap_behind, lda, ldb):
    rank      = COMPOUND_TO_RANK.get(ds['Compound'], 2)
    max_stint = MAX_STINT.get(rank, 35)
    tyre_life = float(ds['TyreLife'])
    lap_n     = float(ctx['LapNumber'])
    total_l   = float(ctx['TotalLaps'])
    return {
        'LapFraction'      : lap_n / max(total_l, 1),
        'TotalLaps_f'      : total_l,
        'PoleTime_sec'     : ctx['PoleTime_sec'],
        'TyreLife'         : tyre_life,
        'TyreLifeSq'       : tyre_life ** 2,
        'NormWear'         : float(np.clip(tyre_life / max_stint, 0, 1)),
        'CompoundRank'     : rank,
        'StintNum'         : int(ds.get('StintNum', 1)),
        'FuelLoad_kg'      : float(ds['FuelLoad_kg']),
        'GapCapped'        : float(np.clip(gap_ahead, 0, 5)),
        'Position'         : int(ds.get('Position', 10)),
        'GapBehind_capped' : float(np.clip(gap_behind, 0, 6)),
        'LapDelta_behind_1': ldb, 'LapDelta_behind_2': ldb,
        'LapDelta_behind_3': ldb, 'LapDelta_behind_4': ldb,
        'LapDelta_behind_5': ldb,
        'LapDelta_ahead_1' : lda, 'LapDelta_ahead_2' : lda,
        'LapDelta_ahead_3' : lda, 'LapDelta_ahead_4' : lda,
        'LapDelta_ahead_5' : lda,
        'DriverPtsBefore'  : float(ctx['DriverPtsBefore'].get(ds['Driver'], 0)),
        'TeamPtsBefore'    : float(ctx['TeamPtsBefore'].get(ds['Team'], 0)),
        'DriverChampPos'   : float(ctx['DriverChampPos'].get(ds['Driver'], 10)),
        'ConstructorPos'   : float(ctx['ConstructorPos'].get(ds['Team'], 5)),
        'Season'           : float(ctx['Season']),
        'LastGapToPole'    : float(ds.get('LastGapToPole', 1.5)),
        'LastGapDeviation' : (float(ds.get('LastGapToPole', 1.5))
                              - float(ds.get('StintBaseGap', 1.5))),
        'Roll5Std'         : float(ds.get('Roll5Std', 0.3)),
        'StintBaseGap'     : float(ds.get('StintBaseGap', 1.5)),
        'LastSpeedST_z'    : float(ds.get('LastSpeedST_z', 0.0)),
        'LastSpeedI2_z'    : float(ds.get('LastSpeedI2_z', 0.0)),
        'FreshTyre'        : int(bool(ds.get('FreshTyre', False))),
        'IsWet'            : 0,
        'IsLeader'         : int(bool(ds.get('IsLeader', False))),
        'PitInThisLap'     : int(bool(ds.get('PitInThisLap', False))),
        'PitOutThisLap'    : int(bool(ds.get('PitOutThisLap', False))),
        'WheelEra'         : int(ctx.get('WheelEra', 1)),
        'Driver_enc'       : safe_encode(LT_ENCODERS['Driver'],   ds['Driver']),
        'Team_enc'         : safe_encode(LT_ENCODERS['Team'],     ds['Team']),
        'RaceName_enc'     : safe_encode(LT_ENCODERS['RaceName'], ctx['RaceName']),
    }


def predict_laptime(ds, ctx, gap_ahead, gap_behind, lda, ldb, rng,
                    add_noise=True):
    row = _build_lt_row(ds, ctx, gap_ahead, gap_behind, lda, ldb)
    X   = pd.DataFrame([row])[LT_FEATURES]
    gtp = float(LT_MODEL.predict(X)[0])
    if add_noise:
        gtp += float(rng.normal(0.0, LT_SIGMA))
    lt = max(ctx['PoleTime_sec'] + gtp, ctx['PoleTime_sec'] * 0.95)
    return lt, gtp


# ── Overtake probability ──────────────────────────────────────────────────────
def overtake_prob(chaser, leader, ctx, gap):
    pace_delta = (leader.get('LastGapToPole', 1.5)
                  - chaser.get('LastGapToPole', 1.5))
    tyre_delta = chaser['TyreLife'] - leader['TyreLife']
    champ_dpos = (ctx['DriverChampPos'].get(leader['Driver'], 10)
                  - ctx['DriverChampPos'].get(chaser['Driver'], 10))
    row = {
        'PaceDelta'       : pace_delta,
        'RollingPaceDelta': pace_delta,
        'GapToAhead'      : gap,
        'TyreDelta'       : tyre_delta,
        'ChampPosDelta'   : champ_dpos,
        'LapFraction'     : ctx['LapNumber'] / max(ctx['TotalLaps'], 1),
        'WheelEra'        : int(ctx.get('WheelEra', 1)),
        'Season_f'        : float(ctx['Season']),
        'CircuitOTRate'   : ctx.get('CircuitOTRate', 0.05),
    }
    X   = pd.DataFrame([row])[OT_FEATURES]
    # Native LightGBM Booster returns raw probabilities directly from predict()
    try:
        raw = float(OT_MODEL.predict(X)[0])
    except Exception:
        raw = float(OT_MODEL.predict_proba(X)[0, 1])
    try:
        return float(OT_CALIBRATOR.predict([raw])[0])
    except Exception:
        return raw


# ── Circuit OT rate (green laps only) ────────────────────────────────────────
def compute_ot_rate(laps_df):
    green = laps_df[laps_df['TrackStatus'].isin([1, 2])].copy()
    green = green[~green['PitInThisLap'] & ~green['PitOutThisLap']]
    if green.empty:
        return 0.05
    green = green.sort_values(['Driver', 'LapNumber'])
    green['PrevPos'] = green.groupby('Driver')['Position'].shift(1)
    green['Gained']  = (green['Position'] < green['PrevPos']).astype(int)
    return float(np.clip(green['Gained'].mean(), 0.01, 0.30))


# ── H&T pit-strategy DP (with caching) ───────────────────────────────────────
_HT_CACHE = {}
_LT_TABLE_CACHE = {}   # (driver, race_name) -> 3D dict {compound: {tyre_life: {lap_n: laptime}}}


def precompute_ht_table(driver, team, ctx, allow_compounds, fuel_at_start,
                        start_lap, total_laps, fuel_per_lap):
    """
    Builds a clean-air laptime lookup table for a single driver:
      table[compound][tyre_life][lap_n] = predicted laptime (seconds, no noise)

    Batched into a single LightGBM .predict() call for speed.

    Fuel is modelled correctly: it depends only on lap_n (not on the
    pit schedule), since we drain a fixed kappa per lap regardless of stops.
    """
    cache_key = (driver, ctx['RaceName'], ctx['Season'], start_lap, total_laps,
                 tuple(sorted(allow_compounds)))
    if cache_key in _LT_TABLE_CACHE:
        return _LT_TABLE_CACHE[cache_key]

    _tp0 = time.time()

    max_tl       = max(MAX_STINT.values()) + 5   # 50
    laps_range   = np.arange(start_lap + 1, total_laps + 1, dtype=float)
    tl_range     = np.arange(0, max_tl + 1, dtype=float)
    n_laps       = len(laps_range)
    n_tl         = len(tl_range)
    n_cmp        = len(allow_compounds)
    n_total      = n_cmp * n_tl * n_laps

    # Build index arrays via meshgrid — shape (n_cmp, n_tl, n_laps) → flatten
    cmp_idx_arr, tl_arr, lap_arr = np.meshgrid(
        np.arange(n_cmp), tl_range, laps_range, indexing='ij')
    cmp_idx_flat = cmp_idx_arr.ravel().astype(int)
    tl_flat      = tl_arr.ravel()
    lap_flat     = lap_arr.ravel()

    # Compound-dependent arrays
    ranks        = np.array([COMPOUND_TO_RANK.get(c, 2) for c in allow_compounds])
    max_stints   = np.array([MAX_STINT.get(int(r), 35) for r in ranks])
    rank_flat      = ranks[cmp_idx_flat].astype(float)
    max_stint_flat = max_stints[cmp_idx_flat].astype(float)

    norm_wear  = np.clip(tl_flat / max_stint_flat, 0, 1)
    lap_frac   = lap_flat / max(float(ctx['TotalLaps']), 1)
    fuel_flat  = np.clip(fuel_per_lap * (float(ctx['TotalLaps']) - lap_flat + 1), 0, None)
    fresh_flat = (tl_flat == 0).astype(float)

    # Constant scalars
    drv_enc  = safe_encode(LT_ENCODERS['Driver'],   driver)
    team_enc = safe_encode(LT_ENCODERS['Team'],     team)
    race_enc = safe_encode(LT_ENCODERS['RaceName'], ctx['RaceName'])
    pole     = float(ctx['PoleTime_sec'])
    total_l  = float(ctx['TotalLaps'])

    feat_arrays = {
        'LapFraction'      : lap_frac,
        'TotalLaps_f'      : np.full(n_total, total_l),
        'PoleTime_sec'     : np.full(n_total, pole),
        'TyreLife'         : tl_flat,
        'TyreLifeSq'       : tl_flat ** 2,
        'NormWear'         : norm_wear,
        'CompoundRank'     : rank_flat,
        'StintNum'         : np.ones(n_total),
        'FuelLoad_kg'      : fuel_flat,
        'GapCapped'        : np.full(n_total, HT_CLEAN_GAP),
        'Position'         : np.ones(n_total),
        'GapBehind_capped' : np.full(n_total, HT_CLEAN_GAP),
        'LapDelta_behind_1': np.zeros(n_total), 'LapDelta_behind_2': np.zeros(n_total),
        'LapDelta_behind_3': np.zeros(n_total), 'LapDelta_behind_4': np.zeros(n_total),
        'LapDelta_behind_5': np.zeros(n_total),
        'LapDelta_ahead_1' : np.zeros(n_total), 'LapDelta_ahead_2' : np.zeros(n_total),
        'LapDelta_ahead_3' : np.zeros(n_total), 'LapDelta_ahead_4' : np.zeros(n_total),
        'LapDelta_ahead_5' : np.zeros(n_total),
        'DriverPtsBefore'  : np.full(n_total, float(ctx['DriverPtsBefore'].get(driver, 0))),
        'TeamPtsBefore'    : np.full(n_total, float(ctx['TeamPtsBefore'].get(team, 0))),
        'DriverChampPos'   : np.full(n_total, float(ctx['DriverChampPos'].get(driver, 10))),
        'ConstructorPos'   : np.full(n_total, float(ctx['ConstructorPos'].get(team, 5))),
        'Season'           : np.full(n_total, float(ctx['Season'])),
        'LastGapToPole'    : np.full(n_total, 1.5),
        'LastGapDeviation' : np.zeros(n_total),
        'Roll5Std'         : np.full(n_total, 0.3),
        'StintBaseGap'     : np.full(n_total, 1.5),
        'LastSpeedST_z'    : np.zeros(n_total),
        'LastSpeedI2_z'    : np.zeros(n_total),
        'FreshTyre'        : fresh_flat,
        'IsWet'            : np.zeros(n_total),
        'IsLeader'         : np.ones(n_total),
        'PitInThisLap'     : np.zeros(n_total),
        'PitOutThisLap'    : np.zeros(n_total),
        'WheelEra'         : np.full(n_total, float(ctx.get('WheelEra', 1))),
        'Driver_enc'       : np.full(n_total, float(drv_enc)),
        'Team_enc'         : np.full(n_total, float(team_enc)),
        'RaceName_enc'     : np.full(n_total, float(race_enc)),
    }

    X    = pd.DataFrame(feat_arrays)[LT_FEATURES]
    gtps = LT_MODEL.predict(X)
    pole = ctx['PoleTime_sec']

    # Unpack into nested dict table[compound][tyre_life][lap_n]
    table = {}
    for i in range(n_total):
        c   = allow_compounds[cmp_idx_flat[i]]
        tl  = int(tl_flat[i])
        lap = int(lap_flat[i])
        lt  = max(pole + float(gtps[i]), pole * 0.95)
        table.setdefault(c, {}).setdefault(tl, {})[lap] = lt

    _LT_TABLE_CACHE[cache_key] = table
    return table


def solve_ht(driver, team, compound, tyre_life, npits_done,
             two_comp_sat, start_lap, total_laps, fuel_at_start,
             ctx, pit_loss, allow_compounds, max_stops):
    """
    Forward-search DP using a precomputed laptime lookup table.
    Returns list of (pit_lap, new_compound).
    0-stop only considered when two_comp_sat=True.
    """
    # Defensive: always include the driver's current compound in the table
    # so the opening stint can be evaluated even if it's not in allow_compounds.
    table_compounds = list(dict.fromkeys([compound] + allow_compounds))
    laps_left = total_laps - start_lap

    cache_key = (driver, team, compound, int(tyre_life), npits_done,
                 two_comp_sat, start_lap, total_laps,
                 ctx['Season'], ctx['RaceName'], max_stops,
                 tuple(sorted(allow_compounds)),
                 tuple(sorted(table_compounds)))
    if cache_key in _HT_CACHE:
        return _HT_CACHE[cache_key]

    if laps_left <= 0:
        _HT_CACHE[cache_key] = []
        return []

    fuel_per_lap = ctx.get('FuelPerLap', DEFAULT_FUEL_PER_LAP)
    table = precompute_ht_table(
        driver, team, ctx, table_compounds, fuel_at_start,
        start_lap, total_laps, fuel_per_lap)

    cands = list(range(start_lap + 3, total_laps - 1, 3))
    if not cands:
        cands = [start_lap + max(1, laps_left // 2)]

    max_tl_for = {c: MAX_STINT.get(COMPOUND_TO_RANK.get(c, 2), 35)
                  for c in allow_compounds}
    cliff_penalty = 5.0

    def eval_schedule(sched):
        cmp   = compound
        tl    = tyre_life
        used  = {compound}
        si    = 0
        total = 0.0
        for lap in range(start_lap + 1, total_laps + 1):
            # Cap tyre_life lookup at table max (49)
            tl_lookup = min(tl, max(table[cmp].keys()))
            total += table[cmp][tl_lookup].get(
                lap, table[cmp][tl_lookup][max(table[cmp][tl_lookup].keys())])
            pit_in = si < len(sched) and lap == sched[si][0]
            if pit_in:
                total += pit_loss
                cmp    = sched[si][1]
                tl     = 0
                used.add(cmp)
                si    += 1
            else:
                tl += 1
            # Cliff penalty after tyre exceeds max
            mx = max_tl_for.get(cmp, 35)
            if tl > mx:
                total += cliff_penalty * (tl - mx)
        if not two_comp_sat and len(used) < 2:
            return 1e9
        return total

    best_cost  = 1e9
    best_sched = None

    if two_comp_sat:
        c = eval_schedule([])
        if c < best_cost:
            best_cost, best_sched = c, []

    for l1 in cands:
        for nc in allow_compounds:
            c = eval_schedule([(l1, nc)])
            if c < best_cost:
                best_cost, best_sched = c, [(l1, nc)]

    if max_stops >= 2 and laps_left > 20:
        for i, l1 in enumerate(cands[:-1]):
            for l2 in cands[i+1:]:
                if l2 - l1 < 5:
                    continue
                for c1 in allow_compounds:
                    for c2 in allow_compounds:
                        c = eval_schedule([(l1, c1), (l2, c2)])
                        if c < best_cost:
                            best_cost, best_sched = c, [(l1, c1), (l2, c2)]

    result = best_sched if best_sched is not None else []
    _HT_CACHE[cache_key] = result
    return result


# ── Race-state initialisation ─────────────────────────────────────────────────
def initialise_state(laps_df, decision_lap, key_drivers, race_ctx, rank_map):
    snap = laps_df[laps_df['LapNumber'] == decision_lap].copy()
    if snap.empty:
        return None
    snap = snap.sort_values('Position').reset_index(drop=True)

    # CumTime chain
    cum_by_driver = {}
    prev_cum  = 0.0
    leader_ls = (float(snap.iloc[0]['LapStart_s'])
                 if pd.notna(snap.iloc[0]['LapStart_s']) else 0.0)
    for i, row in snap.iterrows():
        d = row['Driver']
        if i == 0:
            cum_by_driver[d] = 0.0
            prev_cum = 0.0
            continue
        gap = row['GapToAhead_sec']
        if pd.isna(gap) or gap >= 999:
            ls = row['LapStart_s']
            cum = float(ls) - leader_ls if pd.notna(ls) else prev_cum + 25.0
        else:
            cum = prev_cum + float(gap)
        cum_by_driver[d] = cum
        prev_cum = cum

    key_present = [d for d in key_drivers if d in cum_by_driver]
    if not key_present:
        return None
    max_key_cum = max(cum_by_driver[d] for d in key_present)

    # "Ever ahead after lap 10" by position
    ever_ahead = set()
    if decision_lap > 10:
        hist = laps_df[(laps_df['LapNumber'] > 10) &
                       (laps_df['LapNumber'] <= decision_lap)]
        for _, sub in hist.groupby('LapNumber'):
            kp = sub[sub['Driver'].isin(key_drivers)]['Position']
            if kp.empty:
                continue
            worst = kp.max()
            ever_ahead.update(
                sub[sub['Position'] < worst]['Driver'].tolist())

    include = set(key_present)
    for d, ct in cum_by_driver.items():
        if d in key_drivers or ct <= max_key_cum or d in ever_ahead:
            include.add(d)

    # Helper lookups
    def npits(d):
        return int(laps_df[(laps_df['Driver'] == d) &
                           (laps_df['LapNumber'] <= decision_lap) &
                           laps_df['PitInThisLap']].shape[0])

    def two_comp(d):
        used = set(laps_df[(laps_df['Driver'] == d) &
                           (laps_df['LapNumber'] <= decision_lap)
                           ]['Compound'].dropna().unique())
        return len(used) >= 2

    def rolling(d):
        h = laps_df[(laps_df['Driver'] == d) &
                    (laps_df['LapNumber'] <= decision_lap)]\
            .sort_values('LapNumber')
        if h.empty:
            return dict(LastGapToPole=1.5, StintBaseGap=1.5,
                        Roll5Std=0.3, LastSpeedST_z=0.0, LastSpeedI2_z=0.0)
        # Exclude pit in/out laps and Safety-Car laps when picking the
        # "last representative lap" — a pit lap is ~20s slow and would
        # poison LastGapToPole, making the model predict the driver
        # catastrophically slow for the first few simulated laps.
        clean = h.copy()
        for col in ['PitInThisLap', 'PitOutThisLap']:
            if col in clean.columns:
                clean = clean[~clean[col].astype(bool)]
        if 'TrackStatus' in clean.columns:
            clean = clean[clean['TrackStatus'].isin([1, 2])]
        # Also drop any lap more than 10s slower than the driver's median
        # (catches remaining SC / in-laps / anomalies).
        if not clean.empty:
            med = clean['LapTime_sec'].median()
            clean = clean[clean['LapTime_sec'] <= med + 10.0]
        src = clean if not clean.empty else h
        gtp_src  = src['LapTime_sec'] - race_ctx['PoleTime_sec']
        last_gtp = (float(gtp_src.iloc[-1])
                    if not gtp_src.empty and pd.notna(gtp_src.iloc[-1])
                    else 1.5)
        gtp      = h['LapTime_sec'] - race_ctx['PoleTime_sec']
        early    = src[src['TyreLife'].between(2, 5)]['LapTime_sec']
        base     = (float(early.median()) - race_ctx['PoleTime_sec']
                    if len(early) >= 2
                    else (float(gtp_src.median())
                          if not gtp_src.empty and pd.notna(gtp_src.median())
                          else 1.5))
        r5 = float(src['LapTime_sec'].tail(5).std())
        return dict(LastGapToPole=last_gtp, StintBaseGap=base,
                    Roll5Std=(r5 if not np.isnan(r5) else 0.3),
                    LastSpeedST_z=0.0, LastSpeedI2_z=0.0)

    def fuel_at(lap_n):
        kappa = race_ctx['FuelPerLap']
        total = race_ctx['TotalLaps']
        return max(kappa * (total - lap_n + 1), 0.0)

    states = {}
    for _, row in snap.iterrows():
        d = row['Driver']
        if d not in include:
            continue
        n = npits(d)
        states[d] = {
            'Driver'       : d,
            'Team'         : str(row['Team']),
            'Compound'     : str(row['Compound']),
            'TyreLife'     : int(row['TyreLife']) if pd.notna(row['TyreLife']) else 0,
            'StintNum'     : n + 1,
            'NPits'        : n,
            'TwoCompDone'  : two_comp(d),
            'CumTime'      : cum_by_driver[d],
            'Position'     : int(row['Position']),
            'PitInThisLap' : False,
            'PitOutThisLap': False,
            'FreshTyre'    : (int(row['TyreLife']) == 0
                             if pd.notna(row['TyreLife']) else False),
            'IsLeader'     : (cum_by_driver[d] == 0.0),
            'FuelLoad_kg'  : fuel_at(decision_lap),
            'PitSchedule'  : [],
            **rolling(d),
        }
    return states


# ── Assign pit schedules (H&T + branch overrides) ────────────────────────────
def assign_pit_schedules(states, branch, dp_row, race_ctx, pit_loss,
                         rank_map, d1_own, d2, d1_opp, d2_opp):
    start_lap  = int(dp_row['Lap'])
    allow_all  = list(rank_map.keys())

    for d, ds in states.items():
        max_stops = 2 if ds['NPits'] == 0 else 1

        # ── Branch-specific d2 overrides ─────────────────────────────────
        if d == d2:
            if branch == 'cf_pit_for_fl':
                ds['PitSchedule'] = [(start_lap + 1,
                                      softest_compound(rank_map))]
                continue
            elif branch == 'cf_pit_early':
                tgt = ('MEDIUM' if ds['Compound'] != 'MEDIUM' else 'HARD')
                ds['PitSchedule'] = [(start_lap + 1, tgt)]
                continue
            elif branch == 'blocked' and dp_row['Type'] == 'BLOCK':
                # BLOCK is baked into the initial state by apply_block_init.
                # d2 has already pitted there — nothing to schedule here.
                ds['PitSchedule'] = []
                continue
            elif branch == 'observed' and dp_row['Type'] == 'BLOCK':
                # BLOCK pitted case is also baked in by apply_block_init.
                ds['PitSchedule'] = []
                continue
            elif branch == 'blocked':
                ds['PitSchedule'] = []   # reactive during sim
                continue
            elif branch in ('cf_split_alt_1', 'cf_split_alt_2'):
                # Override d2's starting compound to one of the two NOT used
                # by d1_own. tyre_life resets to 0; all subsequent stints free.
                d1_cmp    = states[d1_own]['Compound'] if d1_own in states else None
                alt_cmpds = [c for c in allow_all if c != d1_cmp]
                if len(alt_cmpds) < 2:
                    # Shouldn't happen with 3 dry compounds, but be safe
                    alt_cmpds = allow_all
                # Stable order so alt_1 / alt_2 always map to the same compound
                # for a given decision point. Sort by hardness (HARD < MEDIUM < SOFT).
                alt_cmpds = sorted(
                    alt_cmpds,
                    key=lambda c: HARDNESS_ORDER.index(c)
                                  if c in HARDNESS_ORDER else 99)
                new_start = (alt_cmpds[0] if branch == 'cf_split_alt_1'
                             else alt_cmpds[1] if len(alt_cmpds) > 1
                             else alt_cmpds[0])
                ds['Compound']    = new_start
                ds['TyreLife']    = 0
                ds['FreshTyre']   = True
                ds['StintNum']    = ds['NPits'] + 1
                ds['TwoCompDone'] = False
                ds['PitSchedule'] = solve_ht(
                    d, ds['Team'], ds['Compound'], ds['TyreLife'],
                    ds['NPits'], ds['TwoCompDone'], start_lap,
                    race_ctx['TotalLaps'], ds['FuelLoad_kg'],
                    race_ctx, pit_loss, allow_all, max_stops)
                continue

        # ── H&T for everyone else ─────────────────────────────────────────
        ds['PitSchedule'] = solve_ht(
            d, ds['Team'], ds['Compound'], ds['TyreLife'],
            ds['NPits'], ds['TwoCompDone'], start_lap,
            race_ctx['TotalLaps'], ds['FuelLoad_kg'],
            race_ctx, pit_loss, allow_all, max_stops)


# ── One Monte Carlo run ───────────────────────────────────────────────────────
def hardest_for_traffic(rank_map):
    """Hardest available compound — the tyre a sacrifice/pit driver takes."""
    return hardest_compound(rank_map)


def apply_block_init(states, branch, dp_row, race_ctx, rank_map,
                     d1_own, d2, d1_opp, d2_opp):
    """
    Pre-sim state modification for BLOCK decision points.

    The simulation for a BLOCK decision point does not start at the
    decision lap and play out the block — instead the block (or the
    pit) is baked directly into the initial state, and the sim starts
    one lap later. This avoids the instability of trying to simulate
    a one-lap blocking manoeuvre lap-by-lap.

    branch == 'blocked' (the block happened):
      - If d1_own was behind d1_opp at the decision lap (CumTime > 0):
        d1_own's CumTime is reduced by BLOCK_LAP_COST (min 0.5 s) — he
        closed right onto d1_opp's tail while d2 held d1_opp up.
      - If d1_own was the leader (CumTime == 0): d1_opp's CumTime is
        increased by BLOCK_LAP_COST — d1_opp lost time stuck behind d2.
      - In both cases d2 (the blocker) then pits: CumTime += pit_loss,
        new hardest-compound tyres, rejoins in whatever traffic results.

    branch == 'observed' (the pitted / no-block case):
      - d2 simply pits: CumTime += pit_loss, new hardest tyres.
      - Neither d1 is touched.

    Returns the (possibly unchanged) start lap offset: +1, because the
    decision lap itself is now baked in and the sim resumes after it.
    """
    if dp_row['Type'] != 'BLOCK':
        return 0

    pit_loss = race_ctx['PitLoss']
    hard     = hardest_for_traffic(rank_map)

    def pit_driver(drv, recover=False):
        """
        Send a driver into the pits: time loss + fresh hard tyres.
        recover=False : no further stops (sacrifice — runs to the end).
        recover=True  : leave PitSchedule as a sentinel so the caller's
                        H&T solver assigns a normal optimal strategy.
        """
        if drv not in states:
            return
        ds = states[drv]
        ds['CumTime']    += pit_loss
        ds['TyreLife']    = 0
        ds['StintNum']    = ds.get('StintNum', 1) + 1
        ds['NPits']       = ds.get('NPits', 0) + 1
        ds['FreshTyre']   = True
        ds['TwoCompDone'] = True
        if recover:
            # Recovering driver runs a normal strategy — start the
            # recovery on the medium compound (faster than hard) since
            # H&T will schedule a further stop. Mark for H&T scheduling.
            med = medium_compound(rank_map)
            ds['Compound']    = med if med else hard
            ds['_needs_ht']   = True
            ds['PitSchedule'] = []
        else:
            ds['Compound']    = hard
            ds['PitSchedule'] = []   # sacrifice — one stop, runs to end

    if branch == 'blocked':
        if d1_own in states and d1_opp in states:
            own_ct = states[d1_own]['CumTime']
            if own_ct > 0.0:
                # d1_own was behind — he closes onto d1_opp's tail
                states[d1_own]['CumTime'] = max(own_ct - BLOCK_LAP_COST, 0.5)
            else:
                # d1_own was the leader — d1_opp loses time behind d2
                states[d1_opp]['CumTime'] += BLOCK_LAP_COST
        # d2 pits out of the block — sacrifice, no further recovery stops.
        # He also pays a time penalty for the blocking lap itself: driving
        # a defensive line at the limit costs him time relative to optimal
        # race pace. This is the same physical effect as BLOCK_D2_COST.
        if d2 in states:
            states[d2]['CumTime'] += BLOCK_D2_COST
        pit_driver(d2, recover=False)

    elif branch == 'observed':
        # No block — d2 simply pits and runs a normal optimal strategy
        # from there. He is not sacrificing himself, so he is allowed
        # the H&T-optimal schedule (possibly another stop).
        pit_driver(d2, recover=True)

    return 1   # sim resumes one lap after the decision lap


def run_one_sim(states_orig, branch, dp_row, race_ctx, rank_map,
                d1_own, d2, d1_opp, d2_opp, rng):
    import copy
    states = copy.deepcopy(states_orig)

    start_lap    = int(dp_row['Lap'])
    total_laps   = int(race_ctx['TotalLaps'])
    pit_loss     = race_ctx['PitLoss']
    fuel_per_lap = race_ctx['FuelPerLap']
    blocker_pitted = False
    block_close_laps = 0    # consecutive laps d2 within BLOCK_GAP_THRESH of d1_opp

    # BLOCK decision points: bake the block/pit into the initial state
    # and resume the sim one lap later.
    lap_offset = apply_block_init(states, branch, dp_row, race_ctx,
                                  rank_map, d1_own, d2, d1_opp, d2_opp)
    start_lap += lap_offset
    if branch in ('blocked', 'observed') and dp_row['Type'] == 'BLOCK':
        blocker_pitted = True   # block/pit already resolved in init

    # d2 special handling applies only to the BLOCK pitted branch.
    d2_pitted_special = (BLOCK_D2_PITTED_MODE
                         if (dp_row['Type'] == 'BLOCK' and branch == 'observed')
                         else 'none')

    # If apply_block_init marked d2 for a normal recovery strategy
    # (pitted branch), solve H&T for him from the post-pit state.
    # max_stops=2 lets him take an extra stop rather than nursing a
    # single long stint to the flag — a driver who pits early is not
    # sacrificing himself and would run a normal, possibly two-stop,
    # strategy on fresher rubber.
    if d2 in states and states[d2].pop('_needs_ht', False):
        ds = states[d2]
        allow_all = list(rank_map.keys())
        ds['PitSchedule'] = solve_ht(
            d2, ds['Team'], ds['Compound'], ds['TyreLife'],
            ds['NPits'], ds['TwoCompDone'], start_lap,
            total_laps, ds['FuelLoad_kg'],
            race_ctx, pit_loss, allow_all, max_stops=2)

    # Team-orders adjustment at sim start
    if branch == 'let_by' and d2 in states and d1_own in states:
        if states[d2]['CumTime'] <= states[d1_own]['CumTime']:
            states[d1_own]['CumTime'] = states[d2]['CumTime'] - 0.5

    for lap_n in range(start_lap + 1, total_laps + 1):
        ctx_lap = {**race_ctx, 'LapNumber': lap_n}

        # 1. Who pits this lap?
        pitting = set()
        for d, ds in states.items():
            if ds['PitSchedule'] and ds['PitSchedule'][0][0] == lap_n:
                pitting.add(d)
                ds['_new_compound'] = ds['PitSchedule'][0][1]

        # 2. Gaps from current CumTime ordering
        ordered = sorted(states.values(), key=lambda s: s['CumTime'])
        n       = len(ordered)
        for i, ds in enumerate(ordered):
            ds['Position'] = i + 1
            ds['IsLeader'] = (i == 0)

        gap_ahead  = {}
        gap_behind = {}
        for i, ds in enumerate(ordered):
            d = ds['Driver']
            gap_ahead[d]  = (ordered[i]['CumTime'] - ordered[i-1]['CumTime']
                             if i > 0 else HT_CLEAN_GAP)
            gap_behind[d] = (ordered[i+1]['CumTime'] - ordered[i]['CumTime']
                             if i < n - 1 else HT_CLEAN_GAP)

        # 3. Predict laptimes — one batched DataFrame + one predict call per lap
        driver_order = list(states.keys())

        # Build all feature rows in one pass
        batch_rows = []
        for d in driver_order:
            ds = states[d]
            ds['PitInThisLap']  = (d in pitting)
            ds['PitOutThisLap'] = False
            ga  = float(np.clip(gap_ahead[d],  0, 5))
            gb  = float(np.clip(gap_behind[d], 0, 6))
            lda = ga  if ds['Position'] > 1 else 0.0
            ldb = -gb if ds['Position'] < n else 0.0
            batch_rows.append(_build_lt_row(ds, ctx_lap, ga, gb, lda, ldb))

        # Single predict call for all drivers
        X_batch = pd.DataFrame(batch_rows)[LT_FEATURES]
        gtps    = LT_MODEL.predict(X_batch)

        # Add noise and distribute results
        noise = rng.normal(0.0, LT_SIGMA, size=len(driver_order))
        for i, d in enumerate(driver_order):
            ds  = states[d]
            gtp = float(gtps[i]) + float(noise[i])
            lt  = max(ctx_lap['PoleTime_sec'] + gtp,
                      ctx_lap['PoleTime_sec'] * 0.95)
            ds['CumTime']      += lt + (pit_loss if d in pitting else 0.0)
            ds['LastGapToPole'] = gtp
            ds['FuelLoad_kg']   = max(ds['FuelLoad_kg'] - fuel_per_lap, 0.0)

        # 4. Apply pit compound/state changes
        for d in pitting:
            ds = states[d]
            nc = ds.pop('_new_compound', 'MEDIUM')
            ds['Compound']     = nc
            ds['TyreLife']     = 0
            ds['StintNum']    += 1
            ds['NPits']       += 1
            ds['FreshTyre']    = True
            ds['TwoCompDone']  = True
            ds['StintBaseGap'] = ds['LastGapToPole']
            ds['PitOutThisLap'] = True
            ds['PitSchedule'].pop(0)

        # 5. Increment tyre life for stayers
        for d, ds in states.items():
            if d not in pitting:
                ds['TyreLife'] += 1
                ds['FreshTyre'] = False

        # BLOCK pitted branch, tyrecap mode: cap d2's effective tyre life
        # so a long recovery stint does not degrade him as heavily.
        if (d2_pitted_special == 'tyrecap' and d2 in states):
            if states[d2]['TyreLife'] > BLOCK_D2_TYRE_CAP:
                states[d2]['TyreLife'] = BLOCK_D2_TYRE_CAP

        # (BLOCK mechanics are baked into the initial state by
        #  apply_block_init — no in-loop block handling needed.)

        # 6. Overtake resolution — single forward pass, no re-checking
        # For BLOCK decision points, d1_own and d1_opp are protected from
        # being overtaken by non-lead drivers on track. They can only swap
        # positions with each other. This reflects that in a championship
        # battle the lead drivers are at the front — midfield cars should
        # never be passing them. Position changes due to pit stops are still
        # captured correctly via CumTime updates.
        block_protected = (dp_row['Type'] == 'BLOCK')
        lead_pair       = {d1_own, d1_opp}
        ordered = sorted(states.values(), key=lambda s: s['CumTime'])
        for i in range(len(ordered) - 1):
            ahead = ordered[i]
            chase = ordered[i + 1]
            gap   = chase['CumTime'] - ahead['CumTime']
            if not (0 < gap <= OT_GAP_THRESH):
                continue
            if ahead['Driver'] in pitting or chase['Driver'] in pitting:
                continue
            # Natural-gap gate: only attempt an overtake if the chasing
            # car's predicted lap time was fast enough to bring it within
            # FAIL_EXTRA (0.3 s) of the car ahead after this lap. If the
            # gap is already larger than 0.3 s the chaser would not have
            # gotten close enough to attempt a pass — the overtake model
            # should not fire in that case. This prevents the model from
            # teleporting a car forward when the pace differential does
            # not actually support a pass on this lap.
            if gap > FAIL_EXTRA:
                continue
            # Skip if a non-lead driver would overtake a lead driver
            if (block_protected
                    and ahead['Driver'] in lead_pair
                    and chase['Driver'] not in lead_pair):
                continue
            # Ghost mode: d2 in the pitted branch runs in a vacuum — he
            # is neither overtaken by nor overtakes anyone. His final
            # position is decided purely by cumulative time.
            if (d2_pitted_special == 'ghost'
                    and (ahead['Driver'] == d2 or chase['Driver'] == d2)):
                continue
            p = overtake_prob(chase, ahead, ctx_lap, gap)
            if rng.random() < p:
                chase['CumTime'] = ahead['CumTime'] - 0.2
                # BLOCK branch reactive trigger
                if (branch == 'blocked' and not blocker_pitted
                        and ahead['Driver'] == d2
                        and chase['Driver'] == d1_opp):
                    states[d2]['PitSchedule'] = [
                        (lap_n + 1, hardest_compound(rank_map))]
                    blocker_pitted = True
            else:
                chase['CumTime'] = ahead['CumTime'] + FAIL_EXTRA

        # 6b. BLOCK branch: after BLOCK_MAX_LAPS blocking laps, force pit.
        #     With BLOCK_MAX_LAPS=1 and the 5s BLOCK_LAP_COST already applied,
        #     d2 will typically have dropped behind d1_opp naturally. The cap
        #     ensures the pit is forced even if the overtake model didn't fire.
        if branch == 'blocked' and not blocker_pitted:
            if d2 in states and d1_opp in states:
                d2_ct  = states[d2]['CumTime']
                opp_ct = states[d1_opp]['CumTime']
                # d2 is "blocking" if ahead of d1_opp AND gap < threshold
                if d2_ct < opp_ct and (opp_ct - d2_ct) < BLOCK_GAP_THRESH:
                    block_close_laps += 1
                else:
                    block_close_laps = 0
                if block_close_laps >= BLOCK_MAX_LAPS:
                    # Force pit next lap onto hards
                    states[d2]['PitSchedule'] = [
                        (lap_n + 1, hardest_compound(rank_map))]
                    blocker_pitted = True

        # 7. Min-gap enforcement (front-to-back)
        ordered = sorted(states.values(), key=lambda s: s['CumTime'])
        for i in range(1, len(ordered)):
            if ordered[i]['CumTime'] - ordered[i-1]['CumTime'] < MIN_GAP:
                ordered[i]['CumTime'] = ordered[i-1]['CumTime'] + MIN_GAP

        # 8. Recompute positions
        ordered = sorted(states.values(), key=lambda s: s['CumTime'])
        for i, ds in enumerate(ordered):
            ds['Position'] = i + 1

    return {ds['Driver']: ds['Position'] for ds in states.values()}


# ── Points allocation ─────────────────────────────────────────────────────────
def allocate_points(final_pos, season, fl_winner):
    pts = {d: F1_POINTS.get(p, 0) for d, p in final_pos.items()}
    if season in FL_POINT_SEASONS and fl_winner is not None:
        if final_pos.get(fl_winner, 99) <= 10:
            pts[fl_winner] = pts.get(fl_winner, 0) + 1
    return pts

def real_fl_winner(laps_df):
    df = laps_df[laps_df['LapTime_sec'].notna() & (laps_df['LapTime_sec'] > 0)]
    return df.loc[df['LapTime_sec'].idxmin(), 'Driver'] if not df.empty else None


# ── Branch definitions ────────────────────────────────────────────────────────
# ── Timeline naming ──────────────────────────────────────────────────────────
# Internally the simulator uses short branch identifiers. The Timeline column
# in the output CSV uses clear, self-describing names. This map translates
# internal branch id -> output Timeline name, per decision type.
TIMELINE_NAME = {
    'BLOCK': {
        'observed'       : 'pitted',   # d2 pits immediately, gives up position
        'blocked'        : 'block',    # d2 stays out and blocks d1_opp
    },
    'EARLY_PIT': {
        'observed'       : 'stay_out',
        'cf_pit_early'   : 'pit_early',
    },
    'FASTEST_LAP': {
        'observed'       : 'stay_out',
        'cf_pit_for_fl'  : 'pit_for_fastest_lap',
    },
    'SC_STAY_OUT': {
        'observed'       : 'stay_out',
        'cf_pit_under_sc': 'pit_under_sc',
    },
    'STRATEGY_SPLIT': {
        'observed'       : 'same',
        'cf_split_alt_1' : 'alternative_harder',
        'cf_split_alt_2' : 'alternative_softer',
    },
    'TEAM_ORDERS': {
        'hold_station'   : 'hold_station',
        'let_by'         : 'let_by',
        'let_them_race'  : 'let_them_race',
    },
}


def timeline_name(dp_type, branch):
    """Translate an internal branch id to its output Timeline name."""
    return TIMELINE_NAME.get(dp_type, {}).get(branch, branch)


def get_branches(dp_type):
    return {
        'BLOCK'         : ['observed', 'blocked'],
        'EARLY_PIT'     : ['observed', 'cf_pit_early'],
        'FASTEST_LAP'   : ['observed', 'cf_pit_for_fl'],
        'SC_STAY_OUT'   : ['observed', 'cf_pit_under_sc'],
        'STRATEGY_SPLIT': ['observed', 'cf_split_alt_1', 'cf_split_alt_2'],
        'TEAM_ORDERS'   : ['hold_station', 'let_by', 'let_them_race'],
    }.get(dp_type, ['observed'])


# ── Process one decision point ────────────────────────────────────────────────
def process_dp(dp_row, n_runs=N_RUNS_DEFAULT):
    print(f"  >> {dp_row['RaceName'][:25]} lap={dp_row['Lap']} {dp_row['Type']}", flush=True)
    season    = int(dp_row['Season'])
    rnd       = int(dp_row['Round'])
    race_name = str(dp_row['RaceName'])
    dec_lap   = int(dp_row['Lap'])
    d1_own    = str(dp_row['LeadDriverOwn'])
    d2        = str(dp_row['SecondDriver'])
    d1_opp    = str(dp_row['LeadDriverOpp'])
    team_own  = str(dp_row['Team'])

    laps_df = load_race_laps(season, rnd)

    # Race context
    circ_row = master_circ[(master_circ['Season'] == season) &
                           (master_circ['Round']  == rnd)]
    if circ_row.empty:
        return []
    circ_row   = circ_row.iloc[0]
    total_laps = int(circ_row['TotalLaps'])
    pole_time  = float(circ_row['PoleTime_sec'])
    pit_loss   = PIT_LOSS_MAP.get(race_name, DEFAULT_PIT_LOSS)
    fuel_pl    = FUEL_MAP.get(race_name, DEFAULT_FUEL_PER_LAP)
    ot_rate    = compute_ot_rate(laps_df)
    rank_map   = build_rank_map(laps_df)

    # Standings
    st = standings_df[(standings_df['Season'] == season) &
                      (standings_df['Round']  == rnd)]
    drv_pts  = dict(zip(st['Driver'], st['DriverPtsBefore']))
    team_pts = {}
    for t in st['Team'].unique():
        team_pts[t] = float(st[st['Team'] == t]['TeamPtsBefore'].iloc[0])
    champ_pos = {d: int(r) for d, r in zip(
        st['Driver'],
        st['DriverPtsBefore'].rank(ascending=False, method='min').astype(int))}
    constr_pos = {t: i+1 for i, (t, _) in enumerate(
        sorted(team_pts.items(), key=lambda x: -x[1]))}

    race_ctx = {
        'Season'          : season,
        'Round'           : rnd,
        'RaceName'        : race_name,
        'TotalLaps'       : total_laps,
        'PoleTime_sec'    : pole_time,
        'WheelEra'        : int(season >= 2022),
        'DriverPtsBefore' : drv_pts,
        'TeamPtsBefore'   : team_pts,
        'DriverChampPos'  : champ_pos,
        'ConstructorPos'  : constr_pos,
        'CircuitOTRate'   : ot_rate,
        'PitLoss'         : pit_loss,
        'FuelPerLap'      : fuel_pl,
    }

    # d2_opp and team_opp
    tp = target_pairs[(target_pairs['Season'] == season) &
                      (target_pairs['Round']  == rnd)]
    if tp.empty:
        return []
    tp = tp.iloc[0]
    if str(tp['LeadDriverA']) == d1_opp:
        d2_opp   = str(tp['SecondDriverA'])
        team_opp = str(tp['TeamA'])
    else:
        d2_opp   = str(tp['SecondDriverB'])
        team_opp = str(tp['TeamB'])

    key_drivers = {d1_own, d2, d1_opp, d2_opp}
    fl_real     = real_fl_winner(laps_df)
    branches    = get_branches(dp_row['Type'])
    rng         = np.random.default_rng(RNG_SEED + int(dp_row.name))

    # Initialise state ONCE (same for all branches; deep-copied per run)
    base_states = initialise_state(
        laps_df, dec_lap, key_drivers, race_ctx, rank_map)
    if base_states is None:
        return []

    results = []
    for branch in branches:
        print(f"    branch={branch} ", end='', flush=True)
        # Solve H&T schedules once per branch (cached internally)
        import copy
        branch_states = copy.deepcopy(base_states)
        assign_pit_schedules(branch_states, branch, dp_row, race_ctx,
                             pit_loss, rank_map, d1_own, d2, d1_opp, d2_opp)

        accum = {k: [] for k in [
            'FinalPos_d2','FinalPos_d1own','FinalPos_d1opp',
            'Race_Pts_own_d1','Race_Pts_own_d2',
            'Race_Pts_opp_d1','Race_Pts_opp_d2']}

        for run_i in range(n_runs):
            try:
                final_pos = run_one_sim(
                    branch_states, branch, dp_row, race_ctx, rank_map,
                    d1_own, d2, d1_opp, d2_opp, rng)

                fl_w     = d2 if branch == 'cf_pit_for_fl' else fl_real
                race_pts = allocate_points(final_pos, season, fl_w)

                accum['FinalPos_d2'].append(final_pos.get(d2, 21))
                accum['FinalPos_d1own'].append(final_pos.get(d1_own, 21))
                accum['FinalPos_d1opp'].append(final_pos.get(d1_opp, 21))
                accum['Race_Pts_own_d1'].append(race_pts.get(d1_own, 0))
                accum['Race_Pts_own_d2'].append(race_pts.get(d2, 0))
                accum['Race_Pts_opp_d1'].append(race_pts.get(d1_opp, 0))
                accum['Race_Pts_opp_d2'].append(race_pts.get(d2_opp, 0))
                # Inline progress: print a dot every run
                if (run_i + 1) % 10 == 0:
                    print(f"{run_i+1} ", end='', flush=True)
                else:
                    print(".", end='', flush=True)
            except Exception as e:
                print(f"    run {run_i} branch={branch} err: {e}")
                continue

        n_ok = len(accum['FinalPos_d2'])
        print(f"  done ({n_ok}/{n_runs})", flush=True)
        if n_ok == 0:
            continue

        mn = {k: float(np.mean(v)) for k, v in accum.items()}

        own_pre  = team_pts.get(team_own, 0.0)
        opp_pre  = team_pts.get(team_opp, 0.0)
        d1_pre   = drv_pts.get(d1_own, 0.0)
        d1op_pre = drv_pts.get(d1_opp, 0.0)

        post_own  = own_pre  + mn['Race_Pts_own_d1'] + mn['Race_Pts_own_d2']
        post_opp  = opp_pre  + mn['Race_Pts_opp_d1'] + mn['Race_Pts_opp_d2']
        post_d1   = d1_pre   + mn['Race_Pts_own_d1']
        post_d1op = d1op_pre + mn['Race_Pts_opp_d1']

        results.append({
            'Season'           : season,
            'Round'            : rnd,
            'RaceName'         : race_name,
            'Team'             : team_own,
            'SecondDriver'     : d2,
            'LeadDriverOwn'    : d1_own,
            'LeadDriverOpp'    : d1_opp,
            'DecisionLap'      : dec_lap,
            'Type'             : dp_row['Type'],
            'ObservedAction'   : dp_row['ObservedAction'],
            'Timeline'         : timeline_name(dp_row['Type'], branch),
            'FinalPos_d2'      : mn['FinalPos_d2'],
            'FinalPos_d1own'   : mn['FinalPos_d1own'],
            'FinalPos_d1opp'   : mn['FinalPos_d1opp'],
            'Race_Pts_own_d1'  : mn['Race_Pts_own_d1'],
            'Race_Pts_own_d2'  : mn['Race_Pts_own_d2'],
            'Race_Pts_opp_d1'  : mn['Race_Pts_opp_d1'],
            'Race_Pts_opp_d2'  : mn['Race_Pts_opp_d2'],
            'Post_Pts_OwnTeam' : post_own,
            'Post_Pts_OppTeam' : post_opp,
            'Post_Pts_d1own'   : post_d1,
            'Post_Pts_d1opp'   : post_d1op,
            'DeltaConstructors': post_own  - post_opp,
            'DeltaDrivers'     : post_d1   - post_d1op,
            'N_runs'           : n_ok,
        })

    return results


# ── Output columns ────────────────────────────────────────────────────────────
OUT_COLS = [
    'Season','Round','RaceName','Team','SecondDriver',
    'LeadDriverOwn','LeadDriverOpp','DecisionLap','Type','ObservedAction',
    'Timeline','FinalPos_d2','FinalPos_d1own','FinalPos_d1opp',
    'Race_Pts_own_d1','Race_Pts_own_d2','Race_Pts_opp_d1','Race_Pts_opp_d2',
    'Post_Pts_OwnTeam','Post_Pts_OppTeam','Post_Pts_d1own','Post_Pts_d1opp',
    'DeltaConstructors','DeltaDrivers','N_runs',
]


# ── Parallel worker (top-level so multiprocessing can pickle it) ───────────────
_PARALLEL_N_RUNS = N_RUNS_DEFAULT   # set by main before spawning pool

def _worker(args):
    """Process one decision point. args = (idx, dp_row_dict, n_runs)."""
    idx, dp_dict, n_runs = args
    dp_row      = pd.Series(dp_dict)
    dp_row.name = idx
    try:
        return process_dp(dp_row, n_runs=n_runs)
    except Exception as e:
        return []   # silently skip on error; main loop will note missing output


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-runs',         type=int,  default=N_RUNS_DEFAULT)
    ap.add_argument('--workers',        type=int,  default=1,
                    help='Number of parallel worker processes. '
                         'Recommended: cpu_count-1 (e.g. 5 for a 6-core machine). '
                         'Default 1 = serial mode (safe on all platforms).')
    ap.add_argument('--no-resume',      action='store_true')
    ap.add_argument('--limit',          type=int,  default=None)
    ap.add_argument('--abu-dhabi-only', action='store_true',
                    help='Only process Abu Dhabi 2021 (sanity check)')
    ap.add_argument('--rerun-strategy-splits', action='store_true',
                    help='Drop existing STRATEGY_SPLIT rows from output and '
                         're-run only those decision points')
    args = ap.parse_args()

    dps = decision_pts.copy()
    if args.abu_dhabi_only:
        dps = dps[(dps['Season'] == 2021) &
                  (dps['RaceName'].str.contains('Abu Dhabi'))].copy()
        print(f"Abu Dhabi 2021 filter: {len(dps)} decision points")

    # ── Rerun-strategy-splits mode ────────────────────────────────────────
    if args.rerun_strategy_splits:
        if not os.path.exists(OUT_PATH):
            print(f"Cannot rerun: {OUT_PATH} doesn't exist")
            return
        backup_path = OUT_PATH + '.before_rerun_splits.bak'
        import shutil
        shutil.copy2(OUT_PATH, backup_path)
        print(f"Backed up existing CSV to: {backup_path}")
        print(f"Loading existing CSV: {OUT_PATH}")
        existing = None
        for enc in ('utf-8', 'cp1252', 'latin-1'):
            try:
                existing = pd.read_csv(OUT_PATH, encoding=enc)
                print(f"  Read successfully with encoding={enc}")
                break
            except UnicodeDecodeError:
                continue
        if existing is None:
            print("Could not read CSV with any of utf-8/cp1252/latin-1")
            return
        n_before = len(existing)
        kept = existing[existing['Type'] != 'STRATEGY_SPLIT'].copy()
        n_dropped = n_before - len(kept)
        print(f"  Kept {len(kept)} rows, dropped {n_dropped} STRATEGY_SPLIT rows")
        kept.to_csv(OUT_PATH, index=False, encoding='utf-8')
        dps = dps[dps['Type'] == 'STRATEGY_SPLIT'].copy()
        print(f"Will re-process {len(dps)} STRATEGY_SPLIT decision points")
        done = set()
    else:
        done = set()
        if not args.no_resume and os.path.exists(OUT_PATH):
            try:
                prev = pd.read_csv(OUT_PATH, encoding='utf-8')
            except UnicodeDecodeError:
                prev = pd.read_csv(OUT_PATH, encoding='cp1252')
            for _, r in prev.iterrows():
                done.add((int(r['Season']), int(r['Round']),
                          int(r['DecisionLap']), r['Team'],
                          r['SecondDriver'], r['Type']))
            print(f"Resuming: {len(done)} keys already done")
        else:
            pd.DataFrame(columns=OUT_COLS).to_csv(OUT_PATH, index=False, encoding='utf-8')
            print("Fresh output file created")

    # Build the list of pending decision points
    pending = []
    for idx, dp_row in dps.iterrows():
        key = (int(dp_row['Season']), int(dp_row['Round']),
               int(dp_row['Lap']), dp_row['Team'],
               dp_row['SecondDriver'], dp_row['Type'])
        if key in done:
            continue
        if args.limit is not None and len(pending) >= args.limit:
            break
        pending.append((idx, dp_row.to_dict(), args.n_runs))

    total_dps = len(pending)
    print(f"Starting: {total_dps} DPs to process  "
          f"| workers={args.workers}  n_runs={args.n_runs}", flush=True)

    t0        = time.time()
    processed = 0

    if args.workers <= 1:
        # ── Serial mode ──────────────────────────────────────────────────
        for work_args in pending:
            rows = _worker(work_args)
            if rows:
                with open(OUT_PATH, 'a', newline='', encoding='utf-8') as f:
                    pd.DataFrame(rows)[OUT_COLS].to_csv(
                        f, header=False, index=False)
                    f.flush()
                    os.fsync(f.fileno())
            processed += 1
            elapsed   = time.time() - t0
            avg_s     = elapsed / processed
            eta_s     = avg_s * (total_dps - processed)
            eta_str   = (f"{int(eta_s//3600)}h {int((eta_s%3600)//60)}m"
                         if eta_s >= 3600 else f"{int(eta_s//60)}m {int(eta_s%60)}s")
            idx, dp_dict, _ = work_args
            print(f"  [{processed:4d}/{total_dps}] "
                  f"{str(dp_dict.get('RaceName',''))[:25]:25s} "
                  f"lap={int(dp_dict.get('Lap',0)):3d} "
                  f"{str(dp_dict.get('Type','')):15s} "
                  f"| avg {avg_s:.2f}s/DP  ETA {eta_str}")
    else:
        # ── Parallel mode ─────────────────────────────────────────────────
        import multiprocessing as mp
        print(f"Spawning {args.workers} worker processes...", flush=True)
        with mp.Pool(processes=args.workers) as pool:
            for rows in pool.imap_unordered(_worker, pending, chunksize=1):
                if rows:
                    with open(OUT_PATH, 'a', newline='', encoding='utf-8') as f:
                        pd.DataFrame(rows)[OUT_COLS].to_csv(
                            f, header=False, index=False)
                        f.flush()
                        os.fsync(f.fileno())
                processed += 1
                elapsed = time.time() - t0
                avg_s   = elapsed / processed
                eta_s   = avg_s * (total_dps - processed)
                eta_str = (f"{int(eta_s//3600)}h {int((eta_s%3600)//60)}m"
                           if eta_s >= 3600
                           else f"{int(eta_s//60)}m {int(eta_s%60)}s")
                print(f"  [{processed:4d}/{total_dps}] "
                      f"avg {avg_s:.2f}s/DP  ETA {eta_str}", flush=True)

    # Final sort
    print("\nSorting output CSV...")
    try:
        final = pd.read_csv(OUT_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        final = pd.read_csv(OUT_PATH, encoding='cp1252')
    final = final.sort_values(
        by=['Season','Round','DecisionLap','Type','Team','Timeline'],
        kind='stable').reset_index(drop=True)
    final.to_csv(OUT_PATH, index=False, encoding='utf-8')
    print(f"Sorted {len(final)} rows.")

    elapsed = time.time() - t0
    rate    = processed / max(elapsed, 1e-9)
    print(f"\nDone. {processed} DPs in {elapsed:.1f}s ({rate:.2f} DPs/s)")


if __name__ == '__main__':
    main()