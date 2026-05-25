"""
calibration/enumerate_strategies.py

Implements the Heine & Thraves (2023) deterministic DP model to enumerate
and score all valid 1-4 stop dry-tyre strategies for each race.

=== Tyre model (H&T Section 2) ===

State per lap n: (compound t, wear w, fuel f, used_two_compounds m)

Lap time:
    mu(t, w, f, pit) = mu0 + alpha_t + beta(w) + g*f + p0*1{pit}

Wear update (no pit):
    w_{n+1} = w_n + gamma(t, f) = w_n + d_t * (1+delta)^(f/F)

Fuel update:
    f_{n+1} = max(f_n - c_t, 0)

Parameters estimated from race data:
    mu0    : baseline lap time (fastest compound, w=0, f=0)
    alpha_t: compound speed penalty relative to fastest compound [seconds]
    g      : fuel effect [s/kg]
    d_t    : wear rate per lap [1/lap], estimated from max observed stint lengths
    beta   : monotone cubic spline beta(w), estimated from residual vs wear data
    c_t    : fuel consumption [kg/lap], from circuit_params
    delta  : fuel-on-wear sensitivity, fixed at 0.20 (H&T)
    F      : fuel tank capacity, fixed at 100 kg
    p0     : pit loss [seconds], from pit_loss.csv

=== Strategy enumeration ===

For each compound sequence of length N_stops+1:
  - Must satisfy two-compound rule (>=2 distinct)
  - Must start on mandatory compound if applicable
  - Max 3 sets per compound
  - Simulate lap-by-lap to compute total race time for each candidate stop schedule
  - Find optimal stop schedule:
      1-stop: analytical closed form
      2-stop: exhaustive O(L^2) grid search
      3-stop: coordinate descent
      4-stop: coordinate descent
  - Store optimal stop laps, pit window (±15 laps), and expected race time

=== Viability filter ===

For each driver:
  - Always include observed strategy (force-add with observed stop laps)
  - Fill remaining slots up to TOP_N_VIABLE with best non-observed strategies
  - Strategies are driver-specific (mandatory starting compound)

Outputs:
    data/strategies/possible_strategies_{year}_{round:02d}.csv
    data/strategies/viable_strategies_{year}_{round:02d}.csv
"""
import sys, os, ast, itertools, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from config import DATA_DIR

STRAT_DIR = os.path.join(DATA_DIR, 'strategies')
os.makedirs(STRAT_DIR, exist_ok=True)

# ── Constants (H&T defaults) ──────────────────────────────────────────────────
DELTA   = 0.20    # fuel-on-wear sensitivity
F_CAP   = 100.0   # fuel tank capacity [kg] (notional)
MIN_STINT   = 2   # minimum stint length [laps]
MAX_SETS    = 3   # maximum sets of any single compound
MAX_STOPS   = 4
TOP_N_VIABLE = 5
PIT_WINDOW  = 15  # ± laps for matching

# Compound hardness order (hardest first in terms of durability)
HARDNESS = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']


# ─────────────────────────────────────────────────────────────────────────────
# β SPLINE ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────

def estimate_beta_spline(tyre_dataset_path: str):
    """
    Estimate β(w): additional lap time [s] as a function of normalised tyre
    wear w ∈ [0, 1].

    Method:
      1. Filter to free-air laps (GapForReg >= 2.0s) to remove traffic noise
      2. Fix g = 0.03 s/kg (H&T calibrated value) to avoid collinearity
         between fuel and wear within stints
      3. Compute fuel-corrected lap time: lt_fc = LapTime - g * FuelLoad
      4. Per-stint minimum of lt_fc = fuel-neutral fresh-tyre baseline
      5. wear_residual = lt_fc - stint_min(lt_fc) >= 0 by construction
      6. Bin by normalised wear w, take median per bin
      7. Fit monotone PCHIP spline anchored at β(0) = 0

    d_t values (wear rates) are estimated from 90th percentile maximum
    observed stint lengths per compound rank.

    Returns (beta_spline callable, d_by_rank dict, g float).
    """
    G_FIXED = 0.03  # H&T calibrated fuel coefficient [s/kg]

    if not os.path.exists(tyre_dataset_path):
        print("  tyre_model_dataset.csv not found — using H&T β defaults.")
        spline, d_by_rank = _beta_ht_default()
        return spline, d_by_rank, G_FIXED

    df    = pd.read_csv(tyre_dataset_path, low_memory=False)
    train = df[df['Split'] == 'train'].copy()

    # Filter dirty air
    train = train[train['GapForReg'] >= 3.0].copy()
    print(f"  Free-air training laps (gap>=3s): {len(train)}")

    # d_t from 90th percentile max stint per compound rank
    max_stints = (train.groupby(['Season','Round','Driver','CompoundRank'])
                  ['TyreLife'].max().reset_index())
    d_by_rank = {}
    for rank in [1, 2, 3]:
        p90 = max_stints[
            max_stints['CompoundRank'] == rank]['TyreLife'].quantile(0.90)
        d_by_rank[rank] = 1.0 / max(float(p90), 10.0)
    print(f"  d_t: rank1={d_by_rank[1]:.4f} (~{1/d_by_rank[1]:.0f} laps)  "
          f"rank2={d_by_rank[2]:.4f} (~{1/d_by_rank[2]:.0f} laps)  "
          f"rank3={d_by_rank[3]:.4f} (~{1/d_by_rank[3]:.0f} laps)")

    train['d_t'] = train['CompoundRank'].map(d_by_rank)
    train['w']   = (train['TyreLife'] * train['d_t']).clip(0.0, 1.0)

    # Stint identifier
    train['stint_id'] = (train['Season'].astype(str) + '_' +
                         train['Round'].astype(str) + '_' +
                         train['Driver'].astype(str) + '_' +
                         train['StintNumber'].astype(str))

    # Fuel-corrected lap time
    train['lt_fc'] = train['LapTime_sec'] - G_FIXED * train['FuelLoad_kg']

    # Fresh-tyre baseline: minimum lt_fc in laps 2-5 of each stint.
    # Excludes lap 1 (out-lap, tyre warm-up) which is artificially slow.
    early = train[train['TyreLife'].between(2, 5)]
    stint_early_min = (early.groupby('stint_id')['lt_fc']
                       .min().rename('early_min'))
    train = train.merge(stint_early_min, on='stint_id', how='left')

    # Exclude out-laps and stints with no early-lap baseline
    train = train[(train['TyreLife'] >= 2) & train['early_min'].notna()].copy()
    train['wear_resid'] = (train['lt_fc'] - train['early_min']).clip(0.0, 10.0)

    # Bin by w into 20 bins, take median per bin
    bins    = np.linspace(0.0, 1.0, 21)
    bin_w   = (bins[:-1] + bins[1:]) / 2.0
    bin_idx = np.digitize(train['w'], bins).clip(1, 20) - 1
    train['bin'] = bin_idx
    stats = train.groupby('bin')['wear_resid'].agg(['median','count'])

    # Keep bins with sufficient data
    valid = stats['count'] >= 50
    w_pts = bin_w[valid]
    r_pts = stats['median'][valid].values

    if len(w_pts) < 4:
        print("  Insufficient data — using H&T β defaults.")
        spline, d_by_rank = _beta_ht_default()
        return spline, d_by_rank, G_FIXED

    # Anchor β(0) = 0, enforce monotonicity via cumulative max, fit PCHIP
    w_full = np.concatenate([[0.0], w_pts])
    r_full = np.concatenate([[0.0], r_pts])
    r_mono = np.maximum.accumulate(r_full)
    spline = PchipInterpolator(w_full, r_mono, extrapolate=True)

    print(f"  β spline fitted on {valid.sum()} bins, {len(train)} laps")
    print(f"  β(0.25)={float(spline(0.25)):.3f}s  "
          f"β(0.50)={float(spline(0.50)):.3f}s  "
          f"β(0.75)={float(spline(0.75)):.3f}s  "
          f"β(1.00)={float(spline(1.00)):.3f}s")

    return spline, d_by_rank, G_FIXED


def _beta_ht_default():
    """H&T Figure 6 approximate β spline as fallback."""
    w_pts = np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0])
    r_pts = np.array([0.0, 0.05, 0.15, 0.40, 0.80, 1.50, 2.50, 3.50])
    spline = PchipInterpolator(w_pts, r_pts, extrapolate=True)
    d_by_rank = {1: 1/40, 2: 1/30, 3: 1/22}
    return spline, d_by_rank


# ─────────────────────────────────────────────────────────────────────────────
# RACE PARAMETER ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────

def estimate_race_params(race_laps: pd.DataFrame,
                          available_compounds: list,
                          circuit_params_df: pd.DataFrame,
                          d_by_rank: dict,
                          g_fixed: float = 0.03) -> dict:
    """
    Estimate per-race parameters for the H&T lap time model.

    Returns dict with keys:
        mu0        : baseline lap time [s]
        alpha      : {compound -> speed delta vs fastest [s]}
        g          : fuel coefficient [s/kg]
        c          : {compound -> fuel consumption [kg/lap]}
        kappa      : fuel burn rate [kg/lap] from circuit params
        start_fuel : starting fuel [kg]
        pit_loss   : total pit loss [s]
    """
    racename = race_laps['RaceName'].iloc[0]
    L = int(race_laps['LapNumber'].max())

    cp = circuit_params_df[circuit_params_df['RaceName'] == racename]
    kappa = float(cp['fuel_kpl'].values[0]) if len(cp) > 0 else 1.8
    start_fuel = kappa * L + 1.20 * 0.72

    def to_bool(s):
        return s.astype(str).str.lower().isin(['true', '1', '1.0'])

    race_laps = race_laps.copy()
    race_laps['LapNumber'] = pd.to_numeric(race_laps['LapNumber'], errors='coerce')
    race_laps['LapTime_sec'] = pd.to_numeric(race_laps['LapTime_sec'], errors='coerce')
    race_laps['TyreLife'] = pd.to_numeric(race_laps['TyreLife'], errors='coerce')
    race_laps['FuelLoad'] = (start_fuel - kappa * (race_laps['LapNumber'] - 1)).clip(0)

    race_median = race_laps['LapTime_sec'].median()
    if pd.isna(race_median):
        race_median = 90.0

    clean = race_laps[
        (~to_bool(race_laps.get('PitInThisLap',
            pd.Series(['false']*len(race_laps), index=race_laps.index)))) &
        (~to_bool(race_laps.get('PitOutThisLap',
            pd.Series(['false']*len(race_laps), index=race_laps.index)))) &
        (race_laps['LapTime_sec'].notna()) &
        (race_laps['TyreLife'].notna()) &
        (race_laps['Compound'].isin(available_compounds)) &
        (race_laps['LapTime_sec'] < race_median * 1.12) &
        (race_laps['LapTime_sec'] > race_median * 0.88)
    ].copy()

    if len(clean) < 10:
        # Fallback: use race median and generic parameters
        return {
            'mu0': race_median, 'g': g_fixed,
            'alpha': {c: i * 0.6 for i, c in enumerate(available_compounds)},
            'c': {c: kappa for c in available_compounds},
            'kappa': kappa, 'start_fuel': start_fuel,
        }

    # Estimate alpha (compound speed delta) from fresh laps only.
    # Method: median fuel-corrected laptime per compound on laps 2-5 of each stint.
    # Fresh laps (low wear) mean beta(w)~0, so:
    #   lt_fc = LapTime - g*FuelLoad ≈ mu0 + alpha_c
    # Normalise so softest (fastest) compound = alpha 0.
    # This avoids wear-fuel collinearity that biases OLS estimates.
    compounds_sorted = sorted(available_compounds,
                               key=lambda c: HARDNESS.index(c)
                               if c in HARDNESS else 99)

    fresh = clean[clean['TyreLife'].between(2, 5)].copy()
    fresh['lt_fc'] = fresh['LapTime_sec'] - g_fixed * fresh['FuelLoad']

    alpha_raw = {}
    for c in available_compounds:
        sub = fresh[fresh['Compound'] == c]['lt_fc']
        if len(sub) >= 3:
            alpha_raw[c] = float(sub.median())
        else:
            # Fallback: harder compounds are SLOWER by ~0.6s per hardness step
            # compounds_sorted is hardest-first, so index 0 = hardest = slowest
            rank_in_sorted = compounds_sorted.index(c) if c in compounds_sorted else 0
            n = len(compounds_sorted)
            # rank_in_sorted=0 (hardest) gets largest penalty,
            # rank_in_sorted=n-1 (softest) gets 0 penalty
            alpha_raw[c] = race_median + (n - 1 - rank_in_sorted) * 0.6

    # Normalise: softest compound (highest HARDNESS index = fastest) gets alpha=0
    min_alpha = min(alpha_raw.values())
    alpha = {c: alpha_raw[c] - min_alpha for c in available_compounds}

    # mu0 = median fuel-corrected laptime on the softest compound, fresh laps
    softest = compounds_sorted[-1]
    fresh_softest = fresh[fresh['Compound'] == softest]['lt_fc']
    if len(fresh_softest) >= 3:
        mu0 = float(fresh_softest.median())
    else:
        mu0 = race_median - g_fixed * (start_fuel / 2)

    if not (55.0 < mu0 < 130.0):
        mu0 = race_median - g_fixed * (start_fuel / 2)

    g = g_fixed

    # Fuel consumption per compound: use kappa for all (H&T use slightly different
    # values per compound but the difference is small — ~0.05 kg/lap)
    c_fuel = {compound: kappa for compound in available_compounds}

    return {
        'mu0': mu0, 'g': g, 'alpha': alpha,
        'c': c_fuel, 'kappa': kappa, 'start_fuel': start_fuel,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LAP-BY-LAP SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

def simulate_strategy(stop_laps: list, compound_seq: list,
                       L: int, params: dict, pit_loss: float,
                       beta_fn, d_by_rank: dict,
                       compound_rank_map: dict) -> float:
    """
    Simulate full race lap by lap using H&T model.
    Returns total expected race time.

    stop_laps    : list of lap numbers where pit stops occur
    compound_seq : list of compounds per stint (len = len(stop_laps) + 1)
    """
    mu0    = params['mu0']
    g      = params['g']
    alpha  = params['alpha']
    c_fuel = params['c']
    F      = params['start_fuel']

    # Build per-lap compound schedule
    stint_start = [1] + stop_laps
    stint_end   = stop_laps + [L + 1]

    total_time = 0.0
    fuel = F
    w    = 0.0

    for stint_idx, (compound, s_start, s_end) in \
            enumerate(zip(compound_seq, stint_start, stint_end)):
        rank = compound_rank_map.get(compound, 2)
        d_t  = d_by_rank.get(rank, 1/30)
        c_t  = c_fuel.get(compound, params['kappa'])
        a_t  = alpha.get(compound, 0.0)

        # Reset wear on pit stop (except first stint)
        if stint_idx > 0:
            w = 0.0
            total_time += pit_loss  # pit loss added once per stop

        for lap in range(s_start, s_end):
            if lap > L:
                break
            # Wear update BEFORE computing lap time (wear at start of lap)
            gamma = d_t * (1.0 + DELTA) ** (fuel / F_CAP)
            beta_w = max(0.0, float(beta_fn(w)))

            lap_time = mu0 + a_t + beta_w + g * fuel
            total_time += lap_time

            # State updates
            w    = min(w + gamma, 1.0)
            fuel = max(fuel - c_t, 0.0)

            # Tyre blown out (w >= 1.0) — infinite time
            if w >= 1.0:
                return float('inf')

    return total_time


# ─────────────────────────────────────────────────────────────────────────────
# OPTIMAL STOP LAP SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def _sim_1stop(k: int, compound_seq: list, L: int, params: dict,
               pit_loss: float, beta_fn, d_by_rank: dict,
               compound_rank_map: dict) -> float:
    """Evaluate 1-stop strategy with stop at lap k."""
    return simulate_strategy([k], compound_seq, L, params, pit_loss,
                              beta_fn, d_by_rank, compound_rank_map)


def find_optimal_1stop(compound_seq: list, L: int, params: dict,
                        pit_loss: float, beta_fn, d_by_rank: dict,
                        compound_rank_map: dict) -> tuple:
    """
    Analytical/golden-section search for optimal 1-stop lap.
    Returns (optimal_stop_lap, optimal_race_time).
    """
    best_k, best_t = L // 2, float('inf')

    # Golden section search over [MIN_STINT, L - MIN_STINT]
    lo, hi = MIN_STINT, L - MIN_STINT
    gr = (5**0.5 - 1) / 2  # golden ratio conjugate
    a, b = lo, hi
    c_gs = int(b - gr * (b - a))
    d_gs = int(a + gr * (b - a))
    fc = _sim_1stop(c_gs, compound_seq, L, params, pit_loss, beta_fn,
                    d_by_rank, compound_rank_map)
    fd = _sim_1stop(d_gs, compound_seq, L, params, pit_loss, beta_fn,
                    d_by_rank, compound_rank_map)

    for _ in range(30):  # converges in ~25 iterations
        if fc < fd:
            b = d_gs
            d_gs, fd = c_gs, fc
            c_gs = int(b - gr * (b - a))
            fc = _sim_1stop(c_gs, compound_seq, L, params, pit_loss, beta_fn,
                            d_by_rank, compound_rank_map)
        else:
            a = c_gs
            c_gs, fc = d_gs, fd
            d_gs = int(a + gr * (b - a))
            fd = _sim_1stop(d_gs, compound_seq, L, params, pit_loss, beta_fn,
                            d_by_rank, compound_rank_map)
        if abs(b - a) <= 1:
            break

    # Check both candidates
    for k in [c_gs, d_gs, (c_gs + d_gs) // 2]:
        k = max(MIN_STINT, min(L - MIN_STINT, k))
        t = _sim_1stop(k, compound_seq, L, params, pit_loss, beta_fn,
                       d_by_rank, compound_rank_map)
        if t < best_t:
            best_t, best_k = t, k

    return best_k, best_t


def find_optimal_2stop(compound_seq: list, L: int, params: dict,
                        pit_loss: float, beta_fn, d_by_rank: dict,
                        compound_rank_map: dict) -> tuple:
    """
    Exhaustive O(L²) grid search for optimal 2-stop strategy.
    Returns (optimal_stop_laps, optimal_race_time).
    """
    best_stops, best_t = [L//3, 2*L//3], float('inf')

    for k1 in range(MIN_STINT, L - 2 * MIN_STINT + 1):
        for k2 in range(k1 + MIN_STINT, L - MIN_STINT + 1):
            t = simulate_strategy([k1, k2], compound_seq, L, params,
                                   pit_loss, beta_fn, d_by_rank,
                                   compound_rank_map)
            if t < best_t:
                best_t, best_stops = t, [k1, k2]

    return best_stops, best_t


def find_optimal_nstop_coordinate(n_stops: int, compound_seq: list,
                                   L: int, params: dict, pit_loss: float,
                                   beta_fn, d_by_rank: dict,
                                   compound_rank_map: dict) -> tuple:
    """
    Coordinate descent for n_stops >= 3.
    Initialise from equal spacing, then alternate golden-section per stop.
    Returns (optimal_stop_laps, optimal_race_time).
    """
    # Initialise: equal spacing
    stops = [round(L * (i + 1) / (n_stops + 1)) for i in range(n_stops)]
    stops = [max(MIN_STINT, min(L - MIN_STINT, s)) for s in stops]

    def total_time(stops_):
        valid = True
        prev = 0
        for s in stops_:
            if s - prev < MIN_STINT:
                valid = False
                break
            prev = s
        if L - stops_[-1] < MIN_STINT:
            valid = False
        if not valid:
            return float('inf')
        return simulate_strategy(stops_, compound_seq, L, params,
                                  pit_loss, beta_fn, d_by_rank,
                                  compound_rank_map)

    best_t = total_time(stops)

    for iteration in range(15):
        improved = False
        for i in range(n_stops):
            lo = stops[i-1] + MIN_STINT if i > 0 else MIN_STINT
            hi = (stops[i+1] - MIN_STINT if i < n_stops - 1
                  else L - MIN_STINT)
            lo, hi = max(MIN_STINT, lo), min(L - MIN_STINT, hi)
            if lo >= hi:
                continue

            # Golden section on this coordinate
            gr = (5**0.5 - 1) / 2
            a, b = lo, hi
            c_g = int(b - gr * (b - a))
            d_g = int(a + gr * (b - a))

            def eval_stop(k):
                trial = list(stops)
                trial[i] = k
                return total_time(trial)

            fc, fd = eval_stop(c_g), eval_stop(d_g)
            for _ in range(20):
                if fc < fd:
                    b = d_g; d_g, fd = c_g, fc
                    c_g = int(b - gr * (b - a))
                    fc = eval_stop(c_g)
                else:
                    a = c_g; c_g, fc = d_g, fd
                    d_g = int(a + gr * (b - a))
                    fd = eval_stop(d_g)
                if abs(b - a) <= 1:
                    break

            best_k = c_g if fc <= fd else d_g
            trial = list(stops); trial[i] = best_k
            t = total_time(trial)
            if t < best_t - 1e-6:
                stops[i] = best_k
                best_t = t
                improved = True

        if not improved:
            break

    return stops, best_t


# ─────────────────────────────────────────────────────────────────────────────
# COMPOUND SEQUENCE GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_sequences(available: list, n_stops: int,
                        mandatory_start: str = None) -> list:
    """
    Generate ALL valid compound sequences for n_stops stops.
    Sequence has n_stops+1 elements (one per stint).

    Rules:
    - Must use >= 2 distinct dry compounds (two-compound rule)
    - Max MAX_SETS sets of any single compound
    - If mandatory_start set, first element must be that compound
    """
    n_stints = n_stops + 1
    seqs = []
    for seq in itertools.product(available, repeat=n_stints):
        if mandatory_start and seq[0] != mandatory_start:
            continue
        if len(set(seq)) < 2:
            continue
        if any(seq.count(c) > MAX_SETS for c in available):
            continue
        seqs.append(list(seq))
    return seqs


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def strategies_match(row, obs_stops: list, obs_compounds: list) -> bool:
    """True if row's compound sequence and stop timing match observed."""
    try:
        seq     = ast.literal_eval(row['CompoundSeq'])
        windows = ast.literal_eval(row['StopWindows'])
    except Exception:
        return False

    sim_cmpds = [str(c) for c in seq[1:]]
    obs_cmpds = [str(c) for c in obs_compounds]
    if sim_cmpds != obs_cmpds:
        return False
    if len(windows) != len(obs_stops):
        return False
    return all(lo <= int(os_) <= hi
               for (lo, hi), os_ in zip(windows, obs_stops))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PER-RACE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def process_race(season: int, rnd: int, race_laps: pd.DataFrame,
                  pairs_row, strategy_df: pd.DataFrame,
                  circuit_df: pd.DataFrame, pit_loss_df: pd.DataFrame,
                  beta_fn, d_by_rank: dict, G_FIXED: float = 0.03) -> tuple:
    """
    Run Phase 1 + Phase 2 for a single race.
    Returns (possible_df, viable_df).
    """
    racename = str(pairs_row['RaceName'])
    L = int(race_laps['LapNumber'].max())
    if L < 10:
        return None, None

    # Pit loss
    pl_row = pit_loss_df[pit_loss_df['RaceName'] == racename]
    pit_loss = float(pl_row['pit_loss_sec'].values[0]) if len(pl_row) > 0 else 22.0

    # Available dry compounds (sorted hardest first by durability)
    all_dry = [c for c in race_laps['Compound'].dropna().astype(str).unique()
               if c not in ('', 'nan', 'UNKNOWN', 'INTERMEDIATE', 'WET')]
    available = sorted(set(all_dry),
                       key=lambda c: HARDNESS.index(c) if c in HARDNESS else 99)
    if not available:
        return None, None

    # Compound rank map: rank 1 = hardest (longest lasting)
    compound_rank_map = {c: i + 1 for i, c in enumerate(available)}

    # Estimate race parameters
    params = estimate_race_params(race_laps, available, circuit_df,
                                  d_by_rank, G_FIXED)

    # ── Phase 1: Enumerate all strategies ─────────────────────────────────────
    rows = []
    for n_stops in range(1, MAX_STOPS + 1):
        seqs = generate_sequences(available, n_stops, mandatory_start=None)
        for seq in seqs:
            # Find optimal stop laps
            if n_stops == 1:
                opt_stops, opt_time = find_optimal_1stop(
                    seq, L, params, pit_loss, beta_fn, d_by_rank, compound_rank_map)
                opt_stops = [opt_stops]
            elif n_stops == 2:
                opt_stops, opt_time = find_optimal_2stop(
                    seq, L, params, pit_loss, beta_fn, d_by_rank, compound_rank_map)
            else:
                opt_stops, opt_time = find_optimal_nstop_coordinate(
                    n_stops, seq, L, params, pit_loss, beta_fn,
                    d_by_rank, compound_rank_map)

            if opt_time == float('inf'):
                continue

            # Validate stint lengths
            stint_starts = [1] + opt_stops
            stint_ends   = opt_stops + [L + 1]
            if any(e - s < MIN_STINT
                   for s, e in zip(stint_starts, stint_ends)):
                continue

            windows = [(max(1, k - PIT_WINDOW), min(L - 1, k + PIT_WINDOW))
                       for k in opt_stops]

            rows.append({
                'Season':       season,
                'Round':        rnd,
                'RaceName':     racename,
                'NStops':       n_stops,
                'CompoundSeq':  str(seq),
                'StopLaps':     str(opt_stops),
                'StopWindows':  str(windows),
                'ExpectedTime': round(opt_time, 3),
            })

    if not rows:
        return None, None

    possible_df = pd.DataFrame(rows).sort_values('ExpectedTime').reset_index(drop=True)

    # ── Phase 2: Viable strategies per driver ──────────────────────────────────
    drivers_teams = []
    for col_d, col_t in [('LeadDriverA', 'TeamA'), ('SecondDriverA', 'TeamA'),
                          ('LeadDriverB', 'TeamB'), ('SecondDriverB', 'TeamB')]:
        d = str(pairs_row.get(col_d, ''))
        t = str(pairs_row.get(col_t, ''))
        if d and d not in ('nan', ''):
            drivers_teams.append((d, t))

    def get_mandatory_start(driver):
        """Get mandatory starting compound for Q3 drivers (pre-2022)."""
        drv_laps = race_laps[race_laps['Driver'] == driver]
        if len(drv_laps) == 0:
            return None
        if 'StartsOnQ2Tyre' in drv_laps.columns:
            flag = drv_laps['StartsOnQ2Tyre'].iloc[0]
            if str(flag).lower() in ('true', '1'):
                lap1 = drv_laps[drv_laps['LapNumber'] == 1]
                if len(lap1) > 0:
                    c = str(lap1['Compound'].iloc[0])
                    if c in available:
                        return c
        # Even without the flag, always check what compound they started on
        lap1 = drv_laps[drv_laps['LapNumber'] == 1]
        if len(lap1) > 0:
            c = str(lap1['Compound'].iloc[0])
            if c in available:
                return c
        return None

    def get_obs(driver):
        row = strategy_df[
            (strategy_df['Season'] == season) &
            (strategy_df['Round']  == rnd) &
            (strategy_df['Driver'] == driver)
        ]
        if len(row) == 0:
            return [], []
        r = row.iloc[0]
        try:
            stops = [int(x) for x in ast.literal_eval(str(r['PitLaps']))]
        except Exception:
            stops = []
        try:
            cmpds = [str(c) for c in ast.literal_eval(str(r['PitCompounds']))]
        except Exception:
            cmpds = []
        return stops, cmpds

    viable_parts = []
    for driver, team in drivers_teams:
        obs_stops, obs_cmpds = get_obs(driver)
        mandatory = get_mandatory_start(driver)

        # Filter possible to this driver's valid strategies
        if mandatory:
            drv_possible = possible_df[
                possible_df['CompoundSeq'].apply(
                    lambda s: ast.literal_eval(s)[0] == mandatory
                )
            ].copy()
        else:
            drv_possible = possible_df.copy()

        # Tag observed matches
        drv_possible = drv_possible.copy()
        drv_possible['ObservedMatch'] = drv_possible.apply(
            lambda r: strategies_match(r, obs_stops, obs_cmpds), axis=1)

        observed_rows  = drv_possible[drv_possible['ObservedMatch']]
        non_observed   = drv_possible[~drv_possible['ObservedMatch']]

        # Take top-N from non-observed
        slots_left  = max(0, TOP_N_VIABLE - len(observed_rows))
        top_non_obs = non_observed.head(slots_left)
        viable      = pd.concat([observed_rows, top_non_obs], ignore_index=True)

        # ── ALWAYS force-add observed strategy ────────────────────────────────
        # Even if it doesn't appear in possible_df (e.g. unusual timing),
        # compute its expected time and add it with ObservedMatch=True
        if obs_stops and obs_cmpds and not drv_possible['ObservedMatch'].any():
            # Find the matching compound sequence in possible
            n_obs_stops = len(obs_stops)
            # Build compound seq: mandatory_start + obs_cmpds
            start_cmp = mandatory if mandatory else (available[0] if available else None)
            if start_cmp and len(obs_cmpds) == n_obs_stops:
                obs_seq = [start_cmp] + list(obs_cmpds)
                if len(set(obs_seq)) >= 2:
                    obs_time = simulate_strategy(
                        obs_stops, obs_seq, L, params, pit_loss,
                        beta_fn, d_by_rank, compound_rank_map)
                    if obs_time < float('inf'):
                        obs_windows = [
                            (max(1, k - PIT_WINDOW), min(L - 1, k + PIT_WINDOW))
                            for k in obs_stops]
                        obs_row = pd.DataFrame([{
                            'Season':       season,
                            'Round':        rnd,
                            'RaceName':     racename,
                            'NStops':       n_obs_stops,
                            'CompoundSeq':  str(obs_seq),
                            'StopLaps':     str(obs_stops),
                            'StopWindows':  str(obs_windows),
                            'ExpectedTime': round(obs_time, 3),
                            'ObservedMatch': True,
                        }])
                        viable = pd.concat([obs_row, viable], ignore_index=True)

        viable['Driver']  = driver
        viable['Team']    = team
        viable['Season']  = season
        viable['Round']   = rnd
        viable['RaceName'] = racename
        viable_parts.append(viable)

    viable_df = pd.concat(viable_parts, ignore_index=True) \
        if viable_parts else pd.DataFrame()

    return possible_df, viable_df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def process_all_races():
    pairs       = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
    strategy_df = pd.read_csv(os.path.join(DATA_DIR, 'master_strategy.csv'))
    circuit_df  = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
    pit_loss_df = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))

    # Estimate β spline once from full dataset
    print("Estimating β spline from tyre dataset...")
    tyre_ds_path = os.path.join(DATA_DIR, 'tyre_model_dataset.csv')
    beta_fn, d_by_rank, G_FIXED = estimate_beta_spline(tyre_ds_path)

    lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
    print(f"Processing {len(lap_files)} races...")

    n_ok, n_fail = 0, 0
    for f in lap_files:
        laps = pd.read_csv(f, low_memory=False)
        if len(laps) == 0:
            continue
        season = int(laps['Season'].iloc[0])
        rnd    = int(laps['Round'].iloc[0])

        pr = pairs[(pairs['Season'] == season) & (pairs['Round'] == rnd)]
        if len(pr) == 0:
            continue
        pairs_row = pr.iloc[0]

        poss_path   = os.path.join(STRAT_DIR,
                        f'possible_strategies_{season}_{rnd:02d}.csv')
        viable_path = os.path.join(STRAT_DIR,
                        f'viable_strategies_{season}_{rnd:02d}.csv')

        # Skip if already done
        if os.path.exists(poss_path) and os.path.exists(viable_path):
            n_ok += 1
            continue

        try:
            possible_df, viable_df = process_race(
                season, rnd, laps, pairs_row, strategy_df,
                circuit_df, pit_loss_df, beta_fn, d_by_rank, G_FIXED)

            if possible_df is None:
                n_fail += 1
                continue

            possible_df.to_csv(poss_path, index=False)
            if viable_df is not None and len(viable_df) > 0:
                viable_df.to_csv(viable_path, index=False)

            n_ok += 1
            if n_ok % 10 == 0:
                print(f"  {n_ok}/{len(lap_files)} races done...")

        except Exception as e:
            import traceback
            print(f"  FAILED {season} R{rnd}: {e}")
            traceback.print_exc()
            n_fail += 1

    print(f"\nDone. {n_ok} succeeded, {n_fail} failed.")
    print(f"Strategy files saved to {STRAT_DIR}/")


if __name__ == '__main__':
    process_all_races()
