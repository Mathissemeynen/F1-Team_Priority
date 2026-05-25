"""
calibration/build_base_table.py

Builds the base table for the Bayesian interval regression: one row per
decision point, carrying the full season/championship state at the time of
the decision, the observed action and its ISTP interval, and the simulated
outcomes of every branch.

Inputs:
  calibration/decision_points.csv          — detection output (Detail has overtake flag)
  calibration/counterfactual_timelines.csv — per-branch simulated outcomes
  calibration/istp_results_v4.csv          — per-branch ISTP intervals
  data/standings_before_race.csv           — championship state before each race
  data/target_pairs.csv                    — driver/team identities

Output:
  calibration/base_table.csv

TEAM_ORDERS reassignment rule:
  If the detected observed branch of a TEAM_ORDERS decision point has no
  ISTP, fall back to the single plausible alternative:
    - overtake occurred      -> the other of {let_by, let_them_race}
    - no overtake occurred   -> the other of {hold_station, let_them_race}
  If that alternative also has no ISTP, the original detected action is kept.
  The column 'ObservedReassigned' flags rows where this happened.
"""
import sys, os, re, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from config import DATA_DIR

CAL_DIR = os.path.dirname(__file__)
DP_PATH   = os.path.join(CAL_DIR, 'decision_points.csv')
CF_PATH   = os.path.join(CAL_DIR, 'counterfactual_timelines.csv')
ISTP_PATH = os.path.join(CAL_DIR, 'istp_results_v4.csv')
STAND_PATH = os.path.join(DATA_DIR, 'standings_before_race.csv')
PAIRS_PATH = os.path.join(DATA_DIR, 'target_pairs.csv')
CIRC_PATH  = os.path.join(DATA_DIR, 'circuit_params.csv')
MC_PATH    = os.path.join(DATA_DIR, 'master_circumstances.csv')
OUT_PATH  = os.path.join(CAL_DIR, 'base_table.csv')

# Lap file cache
_LAPS_CACHE = {}
def load_race_laps(season, rnd):
    key = (int(season), int(rnd))
    if key not in _LAPS_CACHE:
        path = os.path.join(DATA_DIR, f'laps_{key[0]}_{key[1]:02d}.csv')
        if not os.path.exists(path):
            _LAPS_CACHE[key] = None
            return None
        df = pd.read_csv(path, low_memory=False)
        for c in ['LapNumber', 'LapTime_sec', 'Position', 'LapStart_s',
                  'GapToAhead_sec', 'TyreLife', 'FuelLoad_kg', 'TrackStatus']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        for c in ['PitInThisLap', 'PitOutThisLap']:
            if c in df.columns:
                df[c] = df[c].astype(str).str.lower().isin(['true', '1', '1.0'])
        _LAPS_CACHE[key] = df
    return _LAPS_CACHE[key]


def get_race_state(season, rnd, dec_lap, d1_own, d2, d1_opp, d2_opp,
                   circ_map, mc_map):
    """
    Extract the race state at the decision lap for the four key drivers.
    Returns a dict of feature name -> value.
    """
    laps = load_race_laps(season, rnd)
    if laps is None:
        return {}

    focus = [d for d in [d1_own, d2, d1_opp, d2_opp] if d]
    snap  = laps[laps['LapNumber'] == dec_lap].copy()
    if snap.empty:
        return {}

    # ── Per-driver state at decision lap ──────────────────────────────
    drv = {}
    for d in focus:
        rows = snap[snap['Driver'] == d]
        if rows.empty:
            continue
        r = rows.iloc[0]
        drv[d] = {
            'Position'   : int(r['Position']) if pd.notna(r.get('Position')) else None,
            'Compound'   : str(r.get('Compound', '')) if pd.notna(r.get('Compound')) else None,
            'TyreLife'   : int(r['TyreLife']) if pd.notna(r.get('TyreLife')) else None,
            'GapToAhead' : float(r['GapToAhead_sec']) if pd.notna(r.get('GapToAhead_sec')) else None,
        }

    # Build CumTime chain for gap calculations (same logic as initialise_state)
    snap_sorted = snap.sort_values('Position').reset_index(drop=True)
    cum = {}
    prev_cum = 0.0
    for i, r in snap_sorted.iterrows():
        d = r['Driver']
        if i == 0:
            cum[d] = 0.0
            prev_cum = 0.0
            continue
        gap = r['GapToAhead_sec']
        if pd.isna(gap) or gap >= 999:
            prev_cum += 25.0
        else:
            prev_cum += float(gap)
        cum[d] = prev_cum

    # Projected race points (current positions → points)
    pts_table = {1:25, 2:18, 3:15, 4:12, 5:10, 6:8, 7:6, 8:4, 9:2, 10:1}

    # ── Race info ─────────────────────────────────────────────────────
    circ_info  = circ_map.get((season, rnd), {})
    mc_info    = mc_map.get((season, rnd), {})
    total_laps = mc_info.get('TotalLaps', None)
    circ_len   = circ_info.get('CircuitLength_km', None)
    laps_left  = (int(total_laps) - dec_lap) if total_laps else None
    km_left    = (laps_left * circ_len) if (laps_left is not None and circ_len) else None

    out = {
        'TotalLaps'         : total_laps,
        'LapsRemaining'     : laps_left,
        'CircuitLength_km'  : circ_len,
        'KmRemaining'       : round(km_left, 2) if km_left else None,
        'RaceFraction'      : round(dec_lap / total_laps, 4) if total_laps else None,
    }

    # ── Per-driver columns ────────────────────────────────────────────
    driver_labels = {
        d1_own: 'D1Own', d2: 'D2Own', d1_opp: 'D1Opp',
    }
    if d2_opp:
        driver_labels[d2_opp] = 'D2Opp'

    for d, label in driver_labels.items():
        info = drv.get(d, {})
        out[f'{label}_RacePos']    = info.get('Position')
        out[f'{label}_Compound']   = info.get('Compound')
        out[f'{label}_TyreLife']   = info.get('TyreLife')
        pos = info.get('Position')
        out[f'{label}_ProjectedPts'] = pts_table.get(pos, 0) if pos else None

    # ── Pairwise gaps (CumTime differences) ───────────────────────────
    pairs = [
        ('D1Own', 'D1Opp', d1_own, d1_opp),
        ('D1Own', 'D2Own', d1_own, d2),
        ('D1Own', 'D2Opp', d1_own, d2_opp),
        ('D1Opp', 'D2Own', d1_opp, d2),
        ('D1Opp', 'D2Opp', d1_opp, d2_opp),
        ('D2Own', 'D2Opp', d2,     d2_opp),
    ]
    for label_a, label_b, da, db in pairs:
        if da and db and da in cum and db in cum:
            out[f'Gap_{label_a}_{label_b}'] = round(cum[da] - cum[db], 3)
        else:
            out[f'Gap_{label_a}_{label_b}'] = None

    return out


def read_csv_any(path):
    """Read a CSV trying UTF-8 then cp1252."""
    try:
        return pd.read_csv(path, encoding='utf-8')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='cp1252')


# ── Overtake-flag parsing ────────────────────────────────────────────────────
_OT_RE = re.compile(r'overtook=(True|False)')

def parse_overtake(detail):
    """Extract the overtake boolean from a decision_points Detail string."""
    if not isinstance(detail, str):
        return None
    m = _OT_RE.search(detail)
    if m is None:
        return None
    return m.group(1) == 'True'


# ── Observed-branch label ────────────────────────────────────────────────────
def observed_branch_label(dp_type, observed_action):
    if dp_type == 'TEAM_ORDERS':
        return str(observed_action)
    mapping = {
        'BLOCK'         : {'blocked': 'block', 'pitted_before_catch': 'pitted'},
        'EARLY_PIT'     : {'early_pit': 'pit_early', 'pitted_early': 'pit_early',
                           'stayed_out': 'stay_out'},
        'FASTEST_LAP'   : {'pitted_for_fl': 'pit_for_fastest_lap',
                           'stayed_out': 'stay_out'},
        'SC_STAY_OUT'   : {'pitted': 'pit_under_sc', 'stayed_out': 'stay_out'},
        'STRATEGY_SPLIT': {'same': 'same', 'split': 'same'},
    }
    default = 'same' if dp_type == 'STRATEGY_SPLIT' else 'stay_out'
    return mapping.get(dp_type, {}).get(str(observed_action), default)


def main():
    print("Loading inputs...")
    dp    = read_csv_any(DP_PATH)
    cf    = read_csv_any(CF_PATH)
    istp  = read_csv_any(ISTP_PATH)
    stand = read_csv_any(STAND_PATH)
    pairs = read_csv_any(PAIRS_PATH)
    circ  = read_csv_any(CIRC_PATH)
    mc    = read_csv_any(MC_PATH)
    print(f"  decision_points       : {len(dp):,}")
    print(f"  counterfactual rows   : {len(cf):,}")
    print(f"  istp rows             : {len(istp):,}")

    # ── Circuit / race info lookups ────────────────────────────────────────
    circ_map = {}
    for _, r in circ.iterrows():
        key = (int(r['Season']), int(r['Round']))
        circ_map[key] = {
            'CircuitLength_km': float(r['CircuitLength_km'])
                if 'CircuitLength_km' in r and pd.notna(r.get('CircuitLength_km'))
                else None,
        }
    mc_map = {}
    for _, r in mc.iterrows():
        key = (int(r['Season']), int(r['Round']))
        mc_map[key] = {
            'TotalLaps': int(r['TotalLaps']) if pd.notna(r.get('TotalLaps')) else None,
        }

    # ── Standings lookup ──────────────────────────────────────────────────────
    # (Season, Round, Driver) -> (Position, DriverPtsBefore)
    drv_pos = {}
    drv_pts = {}
    for _, r in stand.iterrows():
        key = (int(r['Season']), int(r['Round']), str(r['Driver']))
        drv_pos[key] = float(r['Position'])
        drv_pts[key] = float(r['DriverPtsBefore'])

    # (Season, Round, Team) -> (constructor position, TeamPtsBefore)
    team_pts = {}
    for _, r in stand.iterrows():
        key = (int(r['Season']), int(r['Round']), str(r['Team']))
        team_pts[key] = float(r['TeamPtsBefore'])
    team_pos = {}
    for (s, rnd), grp in stand.groupby(['Season', 'Round']):
        tp_one = grp.drop_duplicates('Team')[['Team', 'TeamPtsBefore']]
        tp_one = tp_one.sort_values('TeamPtsBefore', ascending=False)
        for i, (_, tr) in enumerate(tp_one.iterrows()):
            team_pos[(int(s), int(rnd), str(tr['Team']))] = i + 1

    # ── Overtake flag per decision point ──────────────────────────────────────
    dp['Overtake'] = dp['Detail'].apply(parse_overtake)
    dp_key_cols = ['Season', 'Round', 'Team', 'SecondDriver', 'Lap', 'Type']
    overtake_lookup = {}
    for _, r in dp.iterrows():
        key = (int(r['Season']), int(r['Round']), str(r['Team']),
               str(r['SecondDriver']), int(r['Lap']), str(r['Type']))
        overtake_lookup[key] = r['Overtake']

    # ── Index the ISTP table by decision point + branch ──────────────────────
    # istp DP key columns
    istp_dp_key = ['Season', 'Round', 'Team', 'SecondDriver', 'DecisionLap', 'Type']
    istp_by_dp = {}
    for _, r in istp.iterrows():
        key = (int(r['Season']), int(r['Round']), str(r['Team']),
               str(r['SecondDriver']), int(r['DecisionLap']), str(r['Type']))
        istp_by_dp.setdefault(key, {})[str(r['Timeline'])] = {
            'HasISTP'  : bool(r['HasISTP']),
            'ISTP_low' : r['ISTP_low'],
            'ISTP_high': r['ISTP_high'],
            'TP_low'   : r['TP_low'],
            'TP_high'  : r['TP_high'],
            'DC'       : r['DC'],
            'DD'       : r['DD'],
        }

    # ── Index the counterfactual outcomes by decision point + branch ─────────
    cf_by_dp = {}
    for _, r in cf.iterrows():
        key = (int(r['Season']), int(r['Round']), str(r['Team']),
               str(r['SecondDriver']), int(r['DecisionLap']), str(r['Type']))
        cf_by_dp.setdefault(key, {})[str(r['Timeline'])] = r

    # ── Build one row per decision point ─────────────────────────────────────
    out_rows = []
    n_reassigned = 0
    n_no_istp_kept = 0

    # Iterate over unique decision points in the counterfactual table
    cf_dp_keys = sorted(cf_by_dp.keys())
    for key in cf_dp_keys:
        season, rnd, team, d2, dec_lap, dp_type = key
        branches = cf_by_dp[key]                 # {timeline: cf_row}
        istp_branches = istp_by_dp.get(key, {})  # {timeline: istp dict}

        # Any branch row carries the shared identity columns
        any_row   = next(iter(branches.values()))
        race_name = str(any_row['RaceName'])
        d1_own    = str(any_row['LeadDriverOwn'])
        d1_opp    = str(any_row['LeadDriverOpp'])
        obs_act   = str(any_row['ObservedAction'])

        # Rival team: look it up from target_pairs
        pr = pairs[(pairs['Season'] == season) & (pairs['Round'] == rnd)]
        team_opp = None
        d2_opp   = None
        if not pr.empty:
            pr = pr.iloc[0]
            if str(pr['TeamA']) == team:
                team_opp = str(pr['TeamB'])
                d2_opp   = str(pr['SecondDriverB'])
            else:
                team_opp = str(pr['TeamA'])
                d2_opp   = str(pr['SecondDriverA'])

        # ── Determine observed branch and apply reassignment if needed ───────
        obs_lbl = observed_branch_label(dp_type, obs_act)
        observed_reassigned = False

        if dp_type == 'TEAM_ORDERS':
            obs_istp = istp_branches.get(obs_lbl, {})
            if not obs_istp.get('HasISTP', False):
                # Detected observed branch has no ISTP — try fallback.
                overtake = overtake_lookup.get(
                    (season, rnd, team, d2, dec_lap, dp_type))
                if overtake is True:
                    alternatives = {'let_by', 'let_them_race'}
                elif overtake is False:
                    alternatives = {'hold_station', 'let_them_race'}
                else:
                    alternatives = set()
                # The single fallback candidate is the alternative != detected.
                # NOTE: a branch "has an ISTP" if it was optimal for at least
                # one TP value, which is recorded as a non-null TP_low/TP_high.
                # The HasISTP flag in the istp file is only ever True for the
                # detected-observed branch, so we must NOT use it here.
                fallback = None
                for alt in alternatives:
                    if alt != obs_lbl and alt in istp_branches:
                        alt_tp_low = istp_branches[alt].get('TP_low', np.nan)
                        if pd.notna(alt_tp_low):
                            fallback = alt
                            break
                if fallback is not None:
                    obs_lbl = fallback
                    observed_reassigned = True
                    n_reassigned += 1
                else:
                    n_no_istp_kept += 1

        # ── Observed branch ISTP / TP ─────────────────────────────────────────
        # TP_low / TP_high in the istp file are populated for EVERY branch
        # that was optimal for at least one TP value. ISTP_low / ISTP_high are
        # only populated for the detected-observed branch. Since the observed
        # branch here may have been reassigned, read the interval from
        # TP_low / TP_high, which is correct for both the original and the
        # reassigned branch.
        obs_istp = istp_branches.get(obs_lbl, {})
        tp_low   = obs_istp.get('TP_low',  np.nan)
        tp_high  = obs_istp.get('TP_high', np.nan)
        has_istp = pd.notna(tp_low)

        # ── Championship state ────────────────────────────────────────────────
        d1own_pos  = drv_pos.get((season, rnd, d1_own), np.nan)
        d1own_pts  = drv_pts.get((season, rnd, d1_own), np.nan)
        d2own_pos  = drv_pos.get((season, rnd, d2),     np.nan)
        d2own_pts  = drv_pts.get((season, rnd, d2),     np.nan)
        d1opp_pos  = drv_pos.get((season, rnd, d1_opp), np.nan)
        d1opp_pts  = drv_pts.get((season, rnd, d1_opp), np.nan)
        d2opp_pos  = (drv_pos.get((season, rnd, d2_opp), np.nan)
                      if d2_opp else np.nan)
        d2opp_pts  = (drv_pts.get((season, rnd, d2_opp), np.nan)
                      if d2_opp else np.nan)
        own_team_pts  = team_pts.get((season, rnd, team), np.nan)
        own_team_pos  = team_pos.get((season, rnd, team), np.nan)
        opp_team_pts  = (team_pts.get((season, rnd, team_opp), np.nan)
                         if team_opp else np.nan)
        opp_team_pos  = (team_pos.get((season, rnd, team_opp), np.nan)
                         if team_opp else np.nan)

        # ── Race state at decision lap ─────────────────────────────────────
        race_state = get_race_state(
            season, rnd, dec_lap, d1_own, d2, d1_opp, d2_opp,
            circ_map, mc_map)

        # ── Base row ──────────────────────────────────────────────────────────
        row = {
            'Season'        : season,
            'Round'         : rnd,
            'RaceName'      : race_name,
            'DecisionLap'   : dec_lap,
            'Type'          : dp_type,

            'Team'          : team,
            'RivalTeam'     : team_opp,
            'LeadDriverOwn' : d1_own,
            'SecondDriver'  : d2,
            'LeadDriverOpp' : d1_opp,
            'SecondDriverOpp': d2_opp,

            # Championship state before the race — drivers
            'D1Own_ChampPos'  : d1own_pos,
            'D1Own_Pts'       : d1own_pts,
            'D2Own_ChampPos'  : d2own_pos,
            'D2Own_Pts'       : d2own_pts,
            'D1Opp_ChampPos'  : d1opp_pos,
            'D1Opp_Pts'       : d1opp_pts,
            'D2Opp_ChampPos'  : d2opp_pos,
            'D2Opp_Pts'       : d2opp_pts,

            # Championship state before the race — constructors
            'OwnTeam_ConPos'  : own_team_pos,
            'OwnTeam_Pts'     : own_team_pts,
            'RivalTeam_ConPos': opp_team_pos,
            'RivalTeam_Pts'   : opp_team_pts,

            # Race state at the decision lap
            **race_state,

            # Observed action + ISTP
            'ObservedAction'      : obs_act,
            'ObservedBranch'      : obs_lbl,
            'ObservedReassigned'  : observed_reassigned,
            'HasISTP'             : has_istp,
            'TP_low'              : tp_low,
            'TP_high'             : tp_high,
        }

        # ── Per-branch outcomes ───────────────────────────────────────────────
        # For every branch simulated for this DP, attach its DC, DD, and the
        # expected final positions of the four key cars.
        for branch_name, cf_row in branches.items():
            prefix = f'br_{branch_name}'
            row[f'{prefix}_DC']            = cf_row.get('DeltaConstructors', np.nan)
            row[f'{prefix}_DD']            = cf_row.get('DeltaDrivers', np.nan)
            row[f'{prefix}_FinalPos_d1own'] = cf_row.get('FinalPos_d1own', np.nan)
            row[f'{prefix}_FinalPos_d2']    = cf_row.get('FinalPos_d2', np.nan)
            row[f'{prefix}_FinalPos_d1opp'] = cf_row.get('FinalPos_d1opp', np.nan)
            row[f'{prefix}_PostPts_OwnTeam'] = cf_row.get('Post_Pts_OwnTeam', np.nan)
            row[f'{prefix}_PostPts_OppTeam'] = cf_row.get('Post_Pts_OppTeam', np.nan)
            row[f'{prefix}_PostPts_d1own']   = cf_row.get('Post_Pts_d1own', np.nan)
            row[f'{prefix}_PostPts_d1opp']   = cf_row.get('Post_Pts_d1opp', np.nan)

        out_rows.append(row)

    base = pd.DataFrame(out_rows)

    # Stable column ordering: identity + state + observed + branch columns
    id_cols = [
        'Season', 'Round', 'RaceName', 'DecisionLap', 'Type',
        'Team', 'RivalTeam', 'LeadDriverOwn', 'SecondDriver',
        'LeadDriverOpp', 'SecondDriverOpp',
        # Championship state before race
        'D1Own_ChampPos', 'D1Own_Pts', 'D2Own_ChampPos', 'D2Own_Pts',
        'D1Opp_ChampPos', 'D1Opp_Pts', 'D2Opp_ChampPos', 'D2Opp_Pts',
        'OwnTeam_ConPos', 'OwnTeam_Pts', 'RivalTeam_ConPos', 'RivalTeam_Pts',
        # Race context at decision lap
        'TotalLaps', 'LapsRemaining', 'CircuitLength_km', 'KmRemaining',
        'RaceFraction',
        # Driver race state at decision lap
        'D1Own_RacePos', 'D1Own_Compound', 'D1Own_TyreLife', 'D1Own_ProjectedPts',
        'D2Own_RacePos', 'D2Own_Compound', 'D2Own_TyreLife', 'D2Own_ProjectedPts',
        'D1Opp_RacePos', 'D1Opp_Compound', 'D1Opp_TyreLife', 'D1Opp_ProjectedPts',
        'D2Opp_RacePos', 'D2Opp_Compound', 'D2Opp_TyreLife', 'D2Opp_ProjectedPts',
        # Pairwise gaps (CumTime differences, seconds)
        'Gap_D1Own_D1Opp', 'Gap_D1Own_D2Own', 'Gap_D1Own_D2Opp',
        'Gap_D1Opp_D2Own', 'Gap_D1Opp_D2Opp', 'Gap_D2Own_D2Opp',
        # Observed action + ISTP
        'ObservedAction', 'ObservedBranch', 'ObservedReassigned',
        'HasISTP', 'TP_low', 'TP_high',
    ]
    branch_cols = sorted(c for c in base.columns if c.startswith('br_'))
    # Only include id_cols that actually exist (some race-state columns
    # may be missing if a lap file was unavailable)
    id_cols_present = [c for c in id_cols if c in base.columns]
    extra_cols = [c for c in base.columns
                  if c not in id_cols_present and c not in branch_cols]
    base = base[id_cols_present + extra_cols + branch_cols]

    base = base.sort_values(
        ['Season', 'Round', 'DecisionLap', 'Type', 'Team'],
        kind='stable').reset_index(drop=True)

    base.to_csv(OUT_PATH, index=False, encoding='utf-8')

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\nWritten: {OUT_PATH}")
    print(f"  Rows (decision points): {len(base):,}")
    print(f"  Columns               : {len(base.columns)}")
    print(f"  With ISTP             : {base['HasISTP'].sum()} "
          f"({100*base['HasISTP'].sum()/len(base):.1f}%)")
    print(f"  TEAM_ORDERS reassigned: {n_reassigned}")
    print(f"  TEAM_ORDERS no-ISTP kept as detected: {n_no_istp_kept}")
    print()
    print("By Type:")
    for t, sub in base.groupby('Type'):
        print(f"  {t:15s}: {len(sub):4d} rows, "
              f"{sub['HasISTP'].sum():3d} with ISTP")


if __name__ == '__main__':
    main()