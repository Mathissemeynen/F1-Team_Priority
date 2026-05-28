"""
scripts/detect_decision_points.py

Detects strategic decision point opportunities and their observed outcomes.

Output columns: Season, Round, RaceName, Team, SecondDriver, LeadDriverOwn,
                LeadDriverOpp, Lap, Type, ObservedAction, Detail

Types and criteria
──────────────────

BLOCK
  Opportunity : d1_opp pits and emerges behind d2.
  Positive    : d1_opp passes d2 before d2 begins an out-lap (passes on an
                in-lap still counts as a block — d2 held them as long as
                physically possible).

EARLY_PIT  (undercut cover)
  Opportunity : d1_own is ahead of d1_opp AND d2 is between 0.1 s and 5 s
                BEHIND d1_opp (by cumulative time). One opportunity per stint
                per d2 (10-lap cooldown).
  Positive    : d2 pits before d1_opp AND before d1_own. d1_own must still be
                ahead of d2 during d2's out-lap (d2 cannot undercut d1_own).

FASTEST_LAP
  Opportunity : Seasons 2018-2024 only (fastest lap point does not exist in
                2025/2026). In the last 10 laps, d1_opp currently holds the
                fastest lap. d2's tyres are older than 5 laps. Max one per
                race per d2.
  Positive    : d2 pits onto the softest available compound before race end.

STRATEGY_SPLIT
  Opportunity : Season ≥ 2022, lap 1.
  Positive    : d2 and d1_own start on different compounds.

SC_STAY_OUT
  Opportunity : A safety car period starts (SC or VSC; consecutive SC/VSC
                laps with no green lap in between = one period). d1_opp was
                AHEAD of d2 before the SC. d1_opp pits during the SC window.
                d2 is within 12 s of d1_opp on d1_opp's in-lap (cumulative
                time delta). d2 has not pitted in the last 5 laps if on the
                first stint, else 10 laps. SC period must start at least 5
                laps before the end.
  Positive    : d2 stays out during the SC window and pits later in the race.

TEAM_ORDERS  (replaces separate LET_BY and HOLD_STATION)
  Opportunity : Teammates come within 2 s of one another (cumulative time
                delta) with no car between them in position. Window stays open
                until a car appears between them OR the chasing driver pits.
                Baseline lap time = lap time of the leading driver on the lap
                BEFORE the chasing driver first comes within 4 s.
  Observed actions (mutually exclusive, evaluated over the full window):
    hold_station : For the ENTIRE window duration —
                   (a) no significant lap-time spike for the leading driver
                       (< 1 s above baseline on any lap in the window), AND
                   (b) gap stays < 5 s throughout, AND
                   (c) chasing driver does not overtake.
    let_by       : Chasing driver overtakes leading driver AND leading driver
                   does not lose a significant lap time (< 1 s spike) — clean
                   swap, no fight.
    let_them_race: Neither of the above — a fight occurred (spike detected or
                   late overtake after a battle).
"""
import sys, os, ast, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from config import DATA_DIR

OUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'calibration',
                        'decision_points.csv')
HARDNESS = ['HARD', 'MEDIUM', 'SOFT', 'SUPERSOFT', 'ULTRASOFT', 'HYPERSOFT']

# ── Thresholds ────────────────────────────────────────────────────────────────
BLOCK_CATCH_GAP      = 2.0   # s: d1_opp within this to count as blocked
EARLY_PIT_GAP_MIN    = 0.1   # s: d2 must be at least this far behind d1_opp
EARLY_PIT_GAP_MAX    = 5.0   # s: d2 must be within this of d1_opp
EARLY_PIT_COOLDOWN   = 10    # laps between EARLY_PIT opportunities per stint
FL_WINDOW            = 10    # last N laps for fastest lap check
FL_MIN_TYRE_AGE      = 5     # d2 tyres older than this to make FL pit meaningful
SC_MAX_GAP           = 12.0  # s: d2 must be within this of d1_opp on in-lap
SC_MIN_REMAINING     = 5     # laps before end for SC to count
SC_RECENT_PIT_S1     = 5     # laps lookback for recent pit on first stint
SC_RECENT_PIT_OTHER  = 10    # laps lookback for recent pit on other stints
TEAM_ORDERS_GAP      = 2.0   # s: cumulative time gap to open a team-orders window
TEAM_ORDERS_MAX_GAP  = 5.0   # s: gap must stay below this for hold_station
BATTLE_SPIKE         = 1.0   # s: lap time increase above baseline = fight
TEAM_ORDERS_GAP_THRESH    = 4.0   # window open/close gap
TEAM_ORDERS_MIN_WINDOW    = 3     # min lap count in window for hold_station
TEAM_ORDERS_EXCLUDE_FIRST = 10    # exclude windows opening before this lap
TEAM_ORDERS_BATTLE_SPIKE  = 1.0   # lap-time spike threshold for let_by
TEAM_ORDERS_WITHIN_1S     = 1.0   # strong-attack gap threshold
TEAM_ORDERS_ROOM_BEHIND   = 1.5   # gap-behind threshold for room behind chasing driver
SC_WINDOW_EXT             = 6     # laps after SC end during which a d2 pit counts


def detect_for_race(season, rnd, race_laps, pairs_row, circumstances_df,
                    standings_lookup=None):
    racename = str(pairs_row['RaceName'])
    d1a = str(pairs_row['LeadDriverA'])
    d2a = str(pairs_row.get('SecondDriverA', ''))
    d1b = str(pairs_row['LeadDriverB'])
    d2b = str(pairs_row.get('SecondDriverB', ''))

    L = int(race_laps['LapNumber'].max())

    def to_bool(col):
        return race_laps.get(col, pd.Series(['false'] * len(race_laps),
                             index=race_laps.index)
                             ).astype(str).str.lower().isin(['true','1','1.0'])

    race_laps['PitInThisLap']  = to_bool('PitInThisLap')
    race_laps['PitOutThisLap'] = to_bool('PitOutThisLap')
    for col in ['LapTime_sec', 'Position', 'GapToAhead_sec', 'TyreLife', 'LapNumber']:
        race_laps[col] = pd.to_numeric(race_laps[col], errors='coerce')
    race_laps['TrackStatus'] = pd.to_numeric(
        race_laps['TrackStatus'], errors='coerce').fillna(1).astype(int)

    # ── Safety car periods ────────────────────────────────────────────────────
    # Merge consecutive SC/VSC laps (no green between them = one period).
    sc_laps_raw  = set()
    vsc_laps_raw = set()
    if circumstances_df is not None:
        rc = circumstances_df[(circumstances_df['Season'] == season) &
                               (circumstances_df['Round']  == rnd)]
        if len(rc):
            row = rc.iloc[0]
            for col, target in [('SCLaps', sc_laps_raw), ('VSCLaps', vsc_laps_raw)]:
                try:
                    for x in ast.literal_eval(str(row.get(col, '[]'))):
                        target.add(int(float(x)))
                except Exception:
                    pass

    all_sc_vsc = sorted(sc_laps_raw | vsc_laps_raw)
    # Group into periods: new period if gap > 1 lap
    sc_periods = []
    if all_sc_vsc:
        cur = [all_sc_vsc[0]]
        for lap in all_sc_vsc[1:]:
            if lap - cur[-1] <= 1:
                cur.append(lap)
            else:
                sc_periods.append(cur)
                cur = [lap]
        sc_periods.append(cur)

    dry_compounds = [c for c in race_laps['Compound'].dropna().unique()
                     if c in HARDNESS]
    softest = (sorted(dry_compounds,
                      key=lambda c: HARDNESS.index(c))[-1]
               if dry_compounds else None)

    points = []

    for (d2, d1_own, d1_opp, team) in [
        (d2a, d1a, d1b, str(pairs_row['TeamA'])),
        (d2b, d1b, d1a, str(pairs_row['TeamB'])),
    ]:
        if not d2 or d2 in ('nan', ''):
            continue

        laps_d2    = race_laps[race_laps['Driver'] == d2   ].sort_values('LapNumber').reset_index(drop=True)
        laps_d1own = race_laps[race_laps['Driver'] == d1_own].sort_values('LapNumber').reset_index(drop=True)
        laps_d1opp = race_laps[race_laps['Driver'] == d1_opp].sort_values('LapNumber').reset_index(drop=True)

        if len(laps_d2) == 0:
            continue

        idx_d2    = laps_d2.set_index('LapNumber')
        idx_d1own = laps_d1own.set_index('LapNumber')
        idx_d1opp = laps_d1opp.set_index('LapNumber')

        d2_pit_laps   = [int(x) for x in laps_d2[laps_d2['PitInThisLap']]['LapNumber'].tolist()]
        d1own_pit_laps = [int(x) for x in laps_d1own[laps_d1own['PitInThisLap']]['LapNumber'].tolist()]
        d1opp_pit_laps = [int(x) for x in laps_d1opp[laps_d1opp['PitInThisLap']]['LapNumber'].tolist()]

        def mk(lap, typ, action, detail):
            return {'Season': season, 'Round': rnd, 'RaceName': racename,
                    'Team': team, 'SecondDriver': d2,
                    'LeadDriverOwn': d1_own, 'LeadDriverOpp': d1_opp,
                    'Lap': int(lap), 'Type': typ,
                    'ObservedAction': action, 'Detail': str(detail)}

        # Build cumulative time series
        cum = {}
        for drv, dlaps in [(d2, laps_d2), (d1_own, laps_d1own), (d1_opp, laps_d1opp)]:
            t = 0.0
            cum[drv] = {}
            for _, r in dlaps.iterrows():
                lt = r['LapTime_sec']
                if pd.notna(lt):
                    t += float(lt)
                cum[drv][int(r['LapNumber'])] = t

        def cum_gap(drv_behind, drv_ahead, lap):
            """Cumulative time of drv_behind minus drv_ahead. Positive = behind."""
            a = cum.get(drv_behind, {}).get(lap)
            b = cum.get(drv_ahead,  {}).get(lap)
            if a is None or b is None:
                return None
            return a - b

        def stint_at_lap(drv_pit_laps, lap):
            return sum(1 for p in drv_pit_laps if p < lap)

        # ── BLOCK ─────────────────────────────────────────────────────────────
        for opp_pit in d1opp_pit_laps:
            emerge = opp_pit + 1
            while emerge <= L and emerge not in idx_d1opp.index:
                emerge += 1
            if emerge > L or emerge not in idx_d2.index:
                continue

            try:
                pos_d2_e  = int(idx_d2.loc[emerge,   'Position'])
                pos_opp_e = int(idx_d1opp.loc[emerge,'Position'])
            except (KeyError, ValueError):
                continue
            if pos_opp_e <= pos_d2_e:
                continue  # d1_opp emerged ahead — no blocking opportunity

            # Determine observed action:
            # Positive (blocked) = d1_opp passes d2 before d2 begins an out-lap.
            # d2's out-lap = lap after d2's next pit stop.
            d2_next_pit = next((p for p in d2_pit_laps if p >= emerge), None)
            d2_outlap   = (d2_next_pit + 1) if d2_next_pit else None

            passed_lap = None
            scan_end = d2_outlap if d2_outlap else L + 1
            for fl in range(emerge, scan_end):
                if fl not in idx_d2.index or fl not in idx_d1opp.index:
                    break
                if fl in idx_d2.index and bool(idx_d2.loc[fl, 'PitInThisLap']):
                    # d2 pitting — still counts if d1_opp passes on this in-lap
                    try:
                        fp_d2  = int(idx_d2.loc[fl,   'Position'])
                        fp_opp = int(idx_d1opp.loc[fl,'Position'])
                        if fp_opp < fp_d2:
                            passed_lap = fl
                    except (KeyError, ValueError):
                        pass
                    break
                try:
                    fp_d2  = int(idx_d2.loc[fl,   'Position'])
                    fp_opp = int(idx_d1opp.loc[fl,'Position'])
                except (KeyError, ValueError):
                    break
                if fp_opp < fp_d2:
                    passed_lap = fl
                    break

            action = 'blocked' if passed_lap is not None else 'pitted_before_catch'
            gap_e  = cum_gap(d1_opp, d2, emerge)
            d2c    = str(idx_d2.loc[emerge,   'Compound']) if emerge in idx_d2.index else ''
            oppc   = str(idx_d1opp.loc[emerge,'Compound']) if emerge in idx_d1opp.index else ''
            points.append(mk(emerge, 'BLOCK', action,
                f"d1_opp pitted lap {opp_pit}, emerged P{pos_opp_e} vs d2 P{pos_d2_e}; "
                f"gap={gap_e:.1f}s; d2={d2c} opp={oppc}"
                if gap_e is not None else
                f"d1_opp pitted lap {opp_pit}, emerged P{pos_opp_e} vs d2 P{pos_d2_e}"))

        # ── EARLY_PIT ─────────────────────────────────────────────────────────
        ep_last_fired = -999

        # Compute minimum stint lengths by compound softness
        HARDNESS_LOCAL = ['HARD','MEDIUM','SOFT','SUPERSOFT','ULTRASOFT','HYPERSOFT']
        avail_compounds = sorted(
            [c for c in laps_d2['Compound'].dropna().unique()
             if c in HARDNESS_LOCAL],
            key=lambda c: HARDNESS_LOCAL.index(c))
        n_avail = len(avail_compounds)

        for _, row in laps_d2.iterrows():
            lap = int(row['LapNumber'])
            if row['PitInThisLap'] or row['PitOutThisLap']:
                continue
            if lap - ep_last_fired < EARLY_PIT_COOLDOWN:
                continue
            if lap not in idx_d1own.index or lap not in idx_d1opp.index:
                continue

            # Minimum stint check: pitting too early makes no strategic sense
            comp = str(row.get('Compound', 'MEDIUM'))
            ci   = avail_compounds.index(comp) if comp in avail_compounds else 0
            if n_avail > 0:
                if ci >= n_avail - 1:   min_stint = 5   # softest
                elif ci >= n_avail - 2: min_stint = 10  # medium
                else:                   min_stint = 15  # hardest
            else:
                min_stint = 5
            # Use laps-since-last-pit rather than TyreLife, because
            # TyreLife counts formation lap and is always elevated by ~5
            d2_pits_so_far = [int(p) for p in
                laps_d2[laps_d2['PitInThisLap']==True]['LapNumber']
                .dropna().tolist() if int(p) < lap]
            stint_start_lap = max(d2_pits_so_far) + 1 if d2_pits_so_far else 1
            laps_on_tyre = lap - stint_start_lap + 1
            if laps_on_tyre < min_stint:
                continue

            # d1_own must be ahead of d1_opp
            try:
                pos_own = int(idx_d1own.loc[lap,'Position'])
                pos_opp = int(idx_d1opp.loc[lap,'Position'])
            except (KeyError, ValueError):
                continue
            if pos_own >= pos_opp:
                continue  # d1_own not ahead

            # d2 must be 0.1-5 s BEHIND d1_opp by cumulative time
            gap_d2_opp = cum_gap(d2, d1_opp, lap)  # positive = d2 behind opp
            if gap_d2_opp is None:
                continue
            if not (EARLY_PIT_GAP_MIN <= gap_d2_opp <= EARLY_PIT_GAP_MAX):
                continue

            ep_last_fired = lap

            # Positive observation: d2 pits before d1_opp AND before d1_own,
            # and d1_own stays ahead of d2 during d2's out-lap.
            next_d2_pit   = next((p for p in d2_pit_laps    if p > lap), None)
            next_opp_pit  = next((p for p in d1opp_pit_laps if p > lap), None)
            next_own_pit  = next((p for p in d1own_pit_laps if p > lap), None)

            if (next_d2_pit is not None and
                    (next_opp_pit is None or next_d2_pit < next_opp_pit) and
                    (next_own_pit is None or next_d2_pit < next_own_pit)):
                # Check d1_own still ahead of d2 on d2's out-lap
                d2_out = next_d2_pit + 1
                own_ahead_on_outlap = False
                if d2_out in idx_d2.index and d2_out in idx_d1own.index:
                    try:
                        fp_d2  = int(idx_d2.loc[d2_out,   'Position'])
                        fp_own = int(idx_d1own.loc[d2_out,'Position'])
                        own_ahead_on_outlap = fp_own < fp_d2
                    except (KeyError, ValueError):
                        pass
                action = 'early_pit' if own_ahead_on_outlap else 'stayed_out'
            else:
                action = 'stayed_out'

            d2c   = str(idx_d2.loc[lap,   'Compound']) if lap in idx_d2.index else ''
            oppc  = str(idx_d1opp.loc[lap,'Compound']) if lap in idx_d1opp.index else ''
            points.append(mk(lap, 'EARLY_PIT', action,
                f"d1_own P{pos_own} ahead of d1_opp P{pos_opp}; "
                f"d2 is {gap_d2_opp:.2f}s behind d1_opp; d2={d2c} opp={oppc}"))

        # ── FASTEST_LAP ───────────────────────────────────────────────────────
        if season <= 2024 and softest:
            best_time = float('inf')
            fl_holder = None
            fl_fired  = False

            for ln in range(1, L + 1):
                for drv, didx in [(d1_opp, idx_d1opp),
                                   (d2,     idx_d2),
                                   (d1_own, idx_d1own)]:
                    if ln in didx.index:
                        lt = didx.loc[ln, 'LapTime_sec']
                        if pd.notna(lt) and float(lt) < best_time:
                            best_time = float(lt)
                            fl_holder = drv

                if fl_fired or ln < L - FL_WINDOW or fl_holder != d1_opp:
                    continue
                if ln not in idx_d2.index:
                    continue
                d2_age = idx_d2.loc[ln, 'TyreLife'] if ln in idx_d2.index else np.nan
                if pd.isna(d2_age) or float(d2_age) < FL_MIN_TYRE_AGE:
                    continue

                # Positive: d2 pits onto softest before end
                remaining = laps_d2[laps_d2['LapNumber'] > ln]
                pitted_for_softs = False
                for _, pr in remaining.iterrows():
                    if pr['PitInThisLap']:
                        pit_ln = int(pr['LapNumber'])
                        after  = laps_d2[laps_d2['LapNumber'] > pit_ln]['Compound']
                        if len(after) and str(after.iloc[0]) == softest:
                            pitted_for_softs = True
                        break

                action = 'pitted_for_fl' if pitted_for_softs else 'stayed_out'
                d2c = str(idx_d2.loc[ln,'Compound']) if ln in idx_d2.index else ''
                points.append(mk(ln, 'FASTEST_LAP', action,
                    f"d1_opp holds FL ({best_time:.3f}s); "
                    f"d2={d2c}(age {float(d2_age):.0f}); softest={softest}"))
                fl_fired = True

        # ── STRATEGY_SPLIT ────────────────────────────────────────────────────
        if season >= 2022:
            d2_s  = laps_d2[laps_d2['LapNumber']   == 1]['Compound']
            own_s = laps_d1own[laps_d1own['LapNumber'] == 1]['Compound']
            if len(d2_s) and len(own_s):
                c2, c1 = str(d2_s.iloc[0]), str(own_s.iloc[0])
                if c2 in HARDNESS and c1 in HARDNESS:
                    action = 'split' if c2 != c1 else 'same'
                    points.append(mk(1, 'STRATEGY_SPLIT', action,
                        f"d2 started {c2}, d1_own started {c1}"))

        # ── SC_STAY_OUT ───────────────────────────────────────────────────────
        # Gap measured using LapStart_s difference on last green-flag lap
        # before the SC period. LapStart_s is the session timestamp when each
        # driver crosses S/F at the start of that lap.
        # gap = LapStart_s(d2) - LapStart_s(d1_opp)
        # Positive = d2 starts lap later = d2 is behind d1_opp on track.
        # Criteria:
        #   d1_opp AHEAD of d2 (lower position number) on last green lap
        #   d1_opp pits during SC window
        #   d2 is within 12s of d1_opp on last green lap (LapStart_s diff)
        #   d2 has not pitted recently (5 laps on first stint, 10 otherwise)
        #   SC starts >= 5 laps before end

        # Build LapStart_s index per driver
        def get_lapstart(drv_laps, lap):
            if lap not in drv_laps.index:
                return None
            v = drv_laps.loc[lap, "LapStart_s"]
            return float(v) if pd.notna(v) else None

        idx_d2_ls    = laps_d2.set_index("LapNumber")["LapStart_s"]                        if "LapStart_s" in laps_d2.columns else pd.Series(dtype=float)
        idx_d1opp_ls = laps_d1opp.set_index("LapNumber")["LapStart_s"]                        if "LapStart_s" in laps_d1opp.columns else pd.Series(dtype=float)

        for period in sc_periods:
            sc_start = period[0]
            sc_end   = period[-1]

            if L - sc_start < SC_MIN_REMAINING:
                continue

            sc_window = list(range(sc_start, min(sc_end + SC_WINDOW_EXT, L + 1)))
            opp_pits_in_window = [p for p in d1opp_pit_laps if p in sc_window]
            if not opp_pits_in_window:
                continue
            opp_pit_lap = opp_pits_in_window[0]

            # Find last green-flag lap before SC
            green_lap = None
            for gl in range(sc_start - 1, max(sc_start - 15, 0), -1):
                if gl not in idx_d2.index or gl not in idx_d1opp.index:
                    continue
                ts_vals = race_laps[race_laps["LapNumber"] == gl]["TrackStatus"].dropna()
                if len(ts_vals) and int(ts_vals.iloc[0]) in [1, 2]:
                    green_lap = gl
                    break

            if green_lap is None:
                continue

            # d1_opp must be AHEAD of d2 (lower position number) on last green lap
            try:
                pos_d2_pre  = int(idx_d2.loc[green_lap,    "Position"])
                pos_opp_pre = int(idx_d1opp.loc[green_lap, "Position"])
            except (KeyError, ValueError):
                continue
            if pos_opp_pre >= pos_d2_pre:
                continue

            # On-track gap using LapStart_s
            ls_d2  = idx_d2_ls.get(green_lap)   if green_lap in idx_d2_ls.index   else None
            ls_opp = idx_d1opp_ls.get(green_lap) if green_lap in idx_d1opp_ls.index else None
            if ls_d2 is None or ls_opp is None or pd.isna(ls_d2) or pd.isna(ls_opp):
                continue
            gap_pre = float(ls_d2) - float(ls_opp)
            # gap_pre positive = d2 is behind d1_opp (d2 crosses S/F later)
            # gap_pre == 0.0 means both cars crossed S/F at same time
            # (lap 1 or immediately after red flag) — not meaningful
            if gap_pre <= 0.0 or gap_pre > SC_MAX_GAP:
                continue

            # d2 not pitted recently
            stint = stint_at_lap(d2_pit_laps, sc_start)
            lookback = SC_RECENT_PIT_S1 if stint == 0 else SC_RECENT_PIT_OTHER
            recent_pit = any(sc_start - lookback <= p < sc_start
                             for p in d2_pit_laps)
            if recent_pit:
                continue

            d2_pitted_in_window = any(p in sc_window for p in d2_pit_laps)
            action = "pitted" if d2_pitted_in_window else "stayed_out"

            d2c   = str(idx_d2.loc[sc_start, "Compound"]) if sc_start in idx_d2.index else ""
            d2_age = idx_d2.loc[sc_start, "TyreLife"] if sc_start in idx_d2.index else np.nan
            points.append(mk(sc_start, "SC_STAY_OUT", action,
                f"SC {sc_start}-{sc_end}; d1_opp pitted {opp_pit_lap}; "
                f"d2 P{pos_d2_pre} opp P{pos_opp_pre} (green lap {green_lap}); "
                f"gap={gap_pre:.1f}s; d2={d2c}(age {d2_age:.0f})"
                if pd.notna(d2_age) else
                f"SC {sc_start}-{sc_end}; gap={gap_pre:.1f}s"))


        # ── TEAM_ORDERS ───────────────────────────────────────────────────────
        # Window opens when teammates are within 4s of each other with no car
        # between them in position. Gap measured by LapStart_s difference.
        # Window closes when: a car appears between them, chasing driver pits,
        # or gap exceeds 4s.
        # Baseline = leading driver lap time on lap BEFORE window opens.
        #
        # hold_station: no overtake AND gap never drops below 1s for 3
        #               consecutive laps (no sustained attack)
        # let_by:       chasing driver overtakes within 3 laps of window open
        # let_them_race: everything else

        idx_d2_ls2   = laps_d2.set_index("LapNumber")["LapStart_s"]                        if "LapStart_s" in laps_d2.columns else pd.Series(dtype=float)
        idx_d1own_ls = laps_d1own.set_index("LapNumber")["LapStart_s"]                        if "LapStart_s" in laps_d1own.columns else pd.Series(dtype=float)

        def on_track_gap(lap, drv_behind, drv_ahead, ls_behind_idx, ls_ahead_idx):
            """LapStart_s(behind) - LapStart_s(ahead). Positive = behind is behind."""
            lb = ls_behind_idx.get(lap) if lap in ls_behind_idx.index else None
            la = ls_ahead_idx.get(lap)  if lap in ls_ahead_idx.index  else None
            if lb is None or la is None or pd.isna(lb) or pd.isna(la):
                # Fallback: cumulative lap time
                cb = cum.get(drv_behind,  {}).get(lap)
                ca = cum.get(drv_ahead,   {}).get(lap)
                if cb is None or ca is None:
                    return None
                return cb - ca
            return float(lb) - float(la)

        def no_car_between_pos(lap, pos_lead, pos_chase):
            if abs(pos_lead - pos_chase) == 1:
                return True
            between = set(range(min(pos_lead,pos_chase)+1, max(pos_lead,pos_chase)))
            occupied = set(int(p) for p in
                           race_laps[race_laps["LapNumber"]==lap]["Position"].dropna())
            return len(between & occupied) == 0

        to_window_open  = False
        to_window_start = None
        to_leading      = None
        to_chasing      = None
        to_baseline_lt  = None
        to_window_laps  = []

        def get_lt_local(drv, lap):
            didx = idx_d2 if drv == d2 else idx_d1own
            return float(didx.loc[lap,"LapTime_sec"])                    if lap in didx.index and pd.notna(didx.loc[lap,"LapTime_sec"]) else None

        def close_and_record(window_laps, leading, chasing, baseline_lt,
                              window_start, overtake_happened, overtake_lap):
            if not window_laps and not overtake_happened:
                return

            lead_ls   = idx_d2_ls2   if leading == d2 else idx_d1own_ls
            chase_ls  = idx_d1own_ls if leading == d2 else idx_d2_ls2
            lead_idx_l  = idx_d2   if leading == d2 else idx_d1own
            chase_idx_l = idx_d1own if leading == d2 else idx_d2

            all_laps = window_laps + ([overtake_lap] if overtake_happened and
                                       overtake_lap and overtake_lap not in window_laps
                                       else [])
            all_laps = sorted(set(all_laps))
            wend = all_laps[-1] if all_laps else window_start

            # ── LET_BY check ──────────────────────────────────────────────────
            action = "let_them_race"  # default

            if overtake_happened and overtake_lap:
                # Find nearest green-flag laps on each side of overtake lap
                def is_green(lap):
                    ts = race_laps[race_laps["LapNumber"]==lap]["TrackStatus"].dropna()
                    return len(ts) > 0 and int(ts.iloc[0]) in [1, 2]

                green_before = next((l for l in range(overtake_lap-1, max(1,overtake_lap-6), -1)
                                     if is_green(l) and l in lead_idx_l.index), None)
                green_after  = next((l for l in range(overtake_lap+1, overtake_lap+6)
                                     if is_green(l) and l in lead_idx_l.index), None)

                if green_before is not None and green_after is not None:
                    lt_ot = lead_idx_l.loc[overtake_lap, "LapTime_sec"]                             if overtake_lap in lead_idx_l.index else np.nan
                    lt_b  = lead_idx_l.loc[green_before, "LapTime_sec"]                             if green_before in lead_idx_l.index else np.nan
                    lt_a  = lead_idx_l.loc[green_after,  "LapTime_sec"]                             if green_after  in lead_idx_l.index else np.nan
                    if (pd.notna(lt_ot) and pd.notna(lt_b) and pd.notna(lt_a)):
                        avg_surrounding = (float(lt_b) + float(lt_a)) / 2.0
                        if float(lt_ot) > avg_surrounding + TEAM_ORDERS_BATTLE_SPIKE:
                            action = "let_by"
                # else: no green laps on both sides → let_them_race

            # ── HOLD_STATION check (only if no overtake) ──────────────────────
            elif not overtake_happened:
                min_window = TEAM_ORDERS_MIN_WINDOW
                if len(window_laps) < min_window:
                    action = "let_them_race"
                else:
                    # Sustained attack: gap≤2s on multiple laps AND at least one ≤1s
                    gaps = []
                    for wl in window_laps:
                        g = on_track_gap(wl, chasing, leading, chase_ls, lead_ls)
                        gaps.append((wl, g))

                    within_2s = [(wl,g) for wl,g in gaps if g is not None and 0 < g <= 2.0]
                    within_1s = [(wl,g) for wl,g in gaps if g is not None and 0 < g <= TEAM_ORDERS_WITHIN_1S]
                    sustained_attack = len(within_2s) > 1 and len(within_1s) >= 1

                    if sustained_attack:
                        action = "let_them_race"
                    else:
                        # Check gap_behind chasing driver on laps where gap≤2s
                        # Gap behind = LapStart_s of car behind chasing driver
                        data_missing = False
                        room_behind_ok = True  # assume ok unless proven otherwise

                        check_laps = [wl for wl,g in within_2s] if within_2s                                      else window_laps[:3]

                        for wl in check_laps:
                            # Position of chasing driver
                            try:
                                chase_pos = int(chase_idx_l.loc[wl, "Position"])                                             if wl in chase_idx_l.index else None
                            except: chase_pos = None
                            if chase_pos is None: continue

                            # Find car directly behind chasing driver
                            lap_pos = race_laps[race_laps["LapNumber"]==wl]                                      .dropna(subset=["Position"])                                      .sort_values("Position")
                            behind_row = lap_pos[lap_pos["Position"] == chase_pos + 1]
                            if len(behind_row) == 0: continue

                            behind_drv = str(behind_row.iloc[0]["Driver"])
                            # Gap behind: LapStart_s(behind) - LapStart_s(chasing)
                            chase_ls_val = chase_ls.get(wl) if wl in chase_ls.index else None
                            # LapStart_s of behind driver
                            behind_lap_row = race_laps[(race_laps["Driver"]==behind_drv) &
                                                        (race_laps["LapNumber"]==wl)]
                            if len(behind_lap_row) == 0:
                                # Try lap before
                                behind_lap_row = race_laps[(race_laps["Driver"]==behind_drv) &
                                                            (race_laps["LapNumber"]==wl-1)]
                                chase_ls_val_prev = chase_ls.get(wl-1)                                                     if (wl-1) in chase_ls.index else None
                                if len(behind_lap_row) == 0 or chase_ls_val_prev is None:
                                    data_missing = True
                                    continue
                                behind_ls = float(behind_lap_row.iloc[0].get("LapStart_s", np.nan))
                                chase_ref = float(chase_ls_val_prev)
                            else:
                                behind_ls = float(behind_lap_row.iloc[0].get("LapStart_s", np.nan))
                                chase_ref = float(chase_ls_val) if chase_ls_val is not None else np.nan

                            if pd.isna(behind_ls) or pd.isna(chase_ref):
                                data_missing = True
                                continue

                            gap_behind = behind_ls - chase_ref
                            if gap_behind <= TEAM_ORDERS_ROOM_BEHIND:
                                room_behind_ok = False
                                break

                        if data_missing and not within_2s:
                            # Flag for manual review — treat as let_them_race
                            action = "let_them_race"
                            # Note: add flag in detail string below
                        elif room_behind_ok:
                            action = "hold_station"
                        else:
                            action = "let_them_race"

            d2c   = str(idx_d2.loc[window_start,   "Compound"])                     if window_start in idx_d2.index else ""
            own_c = str(idx_d1own.loc[window_start,"Compound"])                     if window_start in idx_d1own.index else ""
            detail = (f"window laps {window_start}-{wend}; "
                      f"leading={leading} chasing={chasing}; "
                      f"d2={d2c} own={own_c}; "
                      f"overtook={overtake_happened}(lap {overtake_lap})")
            points.append(mk(window_start, "TEAM_ORDERS", action, detail))

        for lap in range(2, L + 1):
            has_d2  = lap in idx_d2.index
            has_own = lap in idx_d1own.index

            if not has_d2 or not has_own:
                if to_window_open:
                    close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     False, None)
                    to_window_open = False; to_window_laps = []
                continue

            # Chasing driver pits → close window
            if to_window_open:
                c_idx = idx_d2 if to_chasing == d2 else idx_d1own
                if lap in c_idx.index and bool(c_idx.loc[lap,"PitInThisLap"]):
                    close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     False, None)
                    to_window_open = False; to_window_laps = []

            try:
                pos_d2  = int(idx_d2.loc[lap,   "Position"])
                pos_own = int(idx_d1own.loc[lap,"Position"])
            except (KeyError, ValueError):
                if to_window_open:
                    close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     False, None)
                    to_window_open = False; to_window_laps = []
                continue

            leading  = d2 if pos_d2 < pos_own else d1_own
            chasing  = d1_own if leading == d2 else d2
            lead_pos = pos_d2 if leading == d2 else pos_own
            chase_pos= pos_own if leading == d2 else pos_d2

            lead_ls  = idx_d2_ls2   if leading == d2 else idx_d1own_ls
            chase_ls = idx_d1own_ls if leading == d2 else idx_d2_ls2

            gap = on_track_gap(lap, chasing, leading, chase_ls, lead_ls)
            # Window stays open for gap -4 to +4 so overtakes don't close it
            in_range   = (gap is not None and -TEAM_ORDERS_GAP_THRESH <= gap <= TEAM_ORDERS_GAP_THRESH)
            no_between = no_car_between_pos(lap, lead_pos, chase_pos)

            if in_range and no_between and lap > TEAM_ORDERS_EXCLUDE_FIRST:
                if not to_window_open:
                    to_window_open  = True
                    to_window_start = lap
                    to_leading      = leading
                    to_chasing      = chasing
                    to_baseline_lt  = get_lt_local(leading, lap - 1)
                    to_window_laps  = [lap]
                elif leading != to_leading:
                    # Position swap = overtake happened
                    close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     True, lap)
                    to_window_open  = True
                    to_window_start = lap
                    to_leading      = leading
                    to_chasing      = chasing
                    to_baseline_lt  = get_lt_local(leading, lap - 1)
                    to_window_laps  = [lap]
                else:
                    to_window_laps.append(lap)
            else:
                if to_window_open:
                    close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     False, None)
                    to_window_open = False; to_window_laps = []

        if to_window_open:
            close_and_record(to_window_laps, to_leading, to_chasing,
                                     to_baseline_lt, to_window_start,
                                     False, None)

    return points


def run_all():
    pairs         = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
    circumstances = pd.read_csv(os.path.join(DATA_DIR, 'master_circumstances.csv'))
    standings     = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
    standings_lookup = standings.set_index(
        ['Season', 'Round', 'Driver'])['DriverPtsBefore'].to_dict()
    lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
    print(f"Processing {len(lap_files)} races...")

    all_points = []
    for fpath in lap_files:
        laps = pd.read_csv(fpath, low_memory=False)
        if len(laps) == 0:
            continue
        s = int(laps['Season'].iloc[0])
        r = int(laps['Round'].iloc[0])
        pr = pairs[(pairs['Season'] == s) & (pairs['Round'] == r)]
        if len(pr) == 0:
            continue
        try:
            dps = detect_for_race(s, r, laps, pr.iloc[0],
                                  circumstances, standings_lookup)
            all_points.extend(dps)
        except Exception as e:
            import traceback
            print(f"  FAILED {s} R{r}: {e}")
            traceback.print_exc()

    if not all_points:
        print("No decision points found.")
        return pd.DataFrame()

    df = pd.DataFrame(all_points)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"\nFound {len(df)} decision point opportunities in "
          f"{df[['Season','Round']].drop_duplicates().shape[0]} races\n")

    summary = df.groupby(['Type', 'ObservedAction']).size().reset_index(name='count')
    for typ in summary['Type'].unique():
        sub = summary[summary['Type'] == typ]
        total = sub['count'].sum()
        print(f"{typ} — {total} total opportunities")
        for _, row in sub.iterrows():
            print(f"  {row['ObservedAction']}: {row['count']}")
        print()

    print(f"Saved: {OUT_PATH}")
    return df


if __name__ == '__main__':
    run_all()