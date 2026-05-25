"""
calibration/run_calibration_v3.py

Orchestrator for the full ISTP calibration pipeline v3.

For each race:
1. Load viable strategies, race laps, circumstances
2. Estimate race parameters (mu0, alpha, etc.)
3. Build RaceSimulator
4. Run 21x21 TP grid search via find_istp_v3
5. Save results to calibration/istp_results_v3.csv

Resumes automatically — skips completed races.

Runtime estimate: ~441 sims × 80 laps × 4 drivers × 40-lap projection
Per race: ~2-5 minutes. Total (176 races): ~6-15 hours.
Run overnight or use multiprocessing (--parallel flag).

Usage:
    python calibration/run_calibration_v3.py
    python calibration/run_calibration_v3.py --parallel 4
"""
import sys, os, glob, ast, argparse, traceback
from typing import Optional
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.interpolate import PchipInterpolator
from config import DATA_DIR, POINTS_SYSTEMS, MODELS_DIR

from calibration.race_simulator import RaceSimulator
from calibration.find_istp_v3   import find_istp
from calibration.enumerate_strategies import (
    estimate_beta_spline, estimate_race_params
)

STRAT_DIR    = os.path.join(DATA_DIR, 'strategies')
RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'istp_results_v3.csv')
HARDNESS     = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']


def load_global_data():
    pairs        = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
    strategy_df  = pd.read_csv(os.path.join(DATA_DIR, 'master_strategy.csv'))
    circuit_df   = pd.read_csv(os.path.join(DATA_DIR, 'circuit_params.csv'))
    pit_loss_df  = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
    circumstances_df = pd.read_csv(
        os.path.join(DATA_DIR, 'master_circumstances.csv'))

    print("Estimating β spline...")
    tyre_ds = os.path.join(DATA_DIR, 'tyre_model_dataset.csv')
    beta_fn, d_by_rank, G_FIXED = estimate_beta_spline(tyre_ds)

    return (pairs, strategy_df, circuit_df, pit_loss_df,
            circumstances_df, beta_fn, d_by_rank, G_FIXED)


def get_obs(driver: str, season: int, rnd: int,
            strategy_df: pd.DataFrame) -> dict:
    row = strategy_df[
        (strategy_df['Season'] == season) &
        (strategy_df['Round']  == rnd) &
        (strategy_df['Driver'] == driver)
    ]
    if len(row) == 0:
        return {'stops': [], 'compounds': []}
    r = row.iloc[0]
    try:
        stops = [int(x) for x in ast.literal_eval(str(r['PitLaps']))]
    except Exception:
        stops = []
    try:
        cmpds = [str(c) for c in ast.literal_eval(str(r['PitCompounds']))]
    except Exception:
        cmpds = []
    return {'stops': stops, 'compounds': cmpds}


def process_race(season, rnd, pairs_row, race_laps, circumstances_df,
                 strategy_df, circuit_df, pit_loss_df,
                 beta_fn, d_by_rank, G_FIXED) -> Optional[dict]:

    racename = str(pairs_row['RaceName'])
    d1a = str(pairs_row['LeadDriverA'])
    d2a = str(pairs_row.get('SecondDriverA', ''))
    d1b = str(pairs_row['LeadDriverB'])
    d2b = str(pairs_row.get('SecondDriverB', ''))
    ta  = str(pairs_row['TeamA'])
    tb  = str(pairs_row['TeamB'])

    L = int(race_laps['LapNumber'].max())
    if L < 10:
        return None

    # Load viable strategies per driver
    viable_path = os.path.join(
        STRAT_DIR, f'viable_strategies_{season}_{rnd:02d}.csv')
    if not os.path.exists(viable_path):
        return None

    viab_df = pd.read_csv(viable_path)

    def get_viable_rows(driver: str) -> list:
        rows = viab_df[viab_df['Driver'] == driver]
        return rows.to_dict('records')

    viable_a = {d1a: get_viable_rows(d1a), d2a: get_viable_rows(d2a)}
    viable_b = {d1b: get_viable_rows(d1b), d2b: get_viable_rows(d2b)}

    if not viable_a[d1a] or not viable_b[d1b]:
        return None

    # Pit loss
    pl_row = pit_loss_df[pit_loss_df['RaceName'] == racename]
    pit_loss    = float(pl_row['pit_loss_sec'].values[0]) \
        if len(pl_row) > 0 else 22.0
    sc_pit_loss = max(5.0, pit_loss * 0.28)

    # Available compounds
    all_dry = [c for c in race_laps['Compound'].dropna().astype(str).unique()
               if c not in ('', 'nan', 'UNKNOWN', 'INTERMEDIATE', 'WET')]
    available = sorted(set(all_dry),
                       key=lambda c: HARDNESS.index(c) if c in HARDNESS else 99)
    compound_rank = {c: i + 1 for i, c in enumerate(available)}

    # Race params
    params = estimate_race_params(
        race_laps, available, circuit_df, d_by_rank, G_FIXED)

    # Points system
    points = POINTS_SYSTEMS.get(season, POINTS_SYSTEMS[2021])

    # Build simulator
    sim = RaceSimulator(
        season=season, rnd=rnd, total_laps=L,
        race_name=racename, race_laps_df=race_laps,
        circumstances_df=circumstances_df,
        viable_a=viable_a, viable_b=viable_b,
        pit_loss=pit_loss, sc_pit_loss=sc_pit_loss,
        mu0=params['mu0'], alpha=params['alpha'],
        d_by_rank=d_by_rank, compound_rank=compound_rank,
        kappa=params['kappa'], start_fuel=params['start_fuel'],
        beta_fn=beta_fn, g=G_FIXED,
        points_system=points,
        d1a=d1a, d2a=d2a, d1b=d1b, d2b=d2b)

    # Observed strategies
    obs_d1a = get_obs(d1a, season, rnd, strategy_df)
    obs_d1b = get_obs(d1b, season, rnd, strategy_df)

    # ISTP search
    result = find_istp(sim, obs_d1a, obs_d1b)

    return {
        'Season':       season,
        'Round':        rnd,
        'RaceName':     racename,
        'TeamA':        ta,
        'TeamB':        tb,
        'LeadDriverA':  d1a,
        'LeadDriverB':  d1b,
        'ObsStopsA':    str(obs_d1a['stops']),
        'ObsCompoundsA': str(obs_d1a['compounds']),
        'ObsStopsB':    str(obs_d1b['stops']),
        'ObsCompoundsB': str(obs_d1b['compounds']),
        'tp_a_low':     result['tp_a_low'],
        'tp_a_high':    result['tp_a_high'],
        'tp_b_low':     result['tp_b_low'],
        'tp_b_high':    result['tp_b_high'],
        'rationalised_a': result['rationalised_a'],
        'rationalised_b': result['rationalised_b'],
        'n_sims':       result['n_sims'],
    }



def main(n_workers: int = 1):
    (pairs, strategy_df, circuit_df, pit_loss_df,
     circumstances_df, beta_fn, d_by_rank, G_FIXED) = load_global_data()

    # Resume
    if os.path.exists(RESULTS_PATH):
        existing   = pd.read_csv(RESULTS_PATH)
        done_keys  = set(zip(existing['Season'], existing['Round']))
        all_results = existing.to_dict('records')
        print(f"Resuming — {len(done_keys)} races already done.")
    else:
        done_keys, all_results = set(), []

    lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
    todo = []
    for f in lap_files:
        try:
            laps = pd.read_csv(f, low_memory=False, nrows=2)
            s, r = int(laps['Season'].iloc[0]), int(laps['Round'].iloc[0])
            if (s, r) not in done_keys:
                todo.append(f)
        except Exception:
            continue

    print(f"{len(todo)} races to process.")

    for f in tqdm(todo, desc="Calibrating"):
        try:
            laps = pd.read_csv(f, low_memory=False)
            s    = int(laps['Season'].iloc[0])
            r    = int(laps['Round'].iloc[0])
            pr   = pairs[(pairs['Season'] == s) & (pairs['Round'] == r)]
            if len(pr) == 0:
                continue

            result = process_race(
                s, r, pr.iloc[0], laps, circumstances_df,
                strategy_df, circuit_df, pit_loss_df,
                beta_fn, d_by_rank, G_FIXED)

            if result:
                all_results.append(result)
                done_keys.add((s, r))
                pd.DataFrame(all_results).to_csv(RESULTS_PATH, index=False)

        except Exception as e:
            print(f"\nERROR {f}: {e}")
            traceback.print_exc()

    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_PATH, index=False)

    n  = len(df)
    ra = df['rationalised_a'].sum() if 'rationalised_a' in df else 0
    rb = df['rationalised_b'].sum() if 'rationalised_b' in df else 0
    print(f"\nDone. {n} races.")
    print(f"Rationalised A: {ra}/{n} ({100*ra/max(n,1):.1f}%)")
    print(f"Rationalised B: {rb}/{n} ({100*rb/max(n,1):.1f}%)")
    if ra > 0:
        rat_a = df[df['rationalised_a']]
        print(f"TP_A: mean_low={rat_a['tp_a_low'].mean():.2f}  "
              f"mean_high={rat_a['tp_a_high'].mean():.2f}")
    if rb > 0:
        rat_b = df[df['rationalised_b']]
        print(f"TP_B: mean_low={rat_b['tp_b_low'].mean():.2f}  "
              f"mean_high={rat_b['tp_b_high'].mean():.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parallel', type=int, default=1)
    args = parser.parse_args()
    main(args.parallel)
