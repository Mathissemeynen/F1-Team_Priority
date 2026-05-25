"""
calibration/diagnose_fl_branch.py
Traces HAM, VER, PER, BOT lap-by-lap for all Abu Dhabi 2021 decision points.
Shows initial standings, final positions, race points, and championship totals.
"""
import sys, os, ast, copy, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np
from config import DATA_DIR, MODELS_DIR

with open(os.path.join(MODELS_DIR, 'laptime_model.pkl'), 'rb') as f: lt_bundle = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'overtake_model.pkl'), 'rb') as f: ot_bundle = pickle.load(f)

sys.path.insert(0, os.path.dirname(__file__))
from simulate_counterfactual import (
    build_states, predict_lt_batch, predict_ot_batch,
    _d_by_rank, _g, FUEL_KPL, HARDNESS, get_pts
)

laps = pd.read_csv(os.path.join(DATA_DIR, 'laps_2021_22.csv'), low_memory=False)
for col in ['LapTime_sec','Position','LapNumber','LapStart_s','TyreLife']:
    laps[col] = pd.to_numeric(laps[col], errors='coerce')
laps['PitInThisLap']  = laps['PitInThisLap'].astype(str).str.lower().isin(['true','1','1.0'])
laps['PitOutThisLap'] = laps['PitOutThisLap'].astype(str).str.lower().isin(['true','1','1.0'])

circ_df = pd.read_csv(os.path.join(DATA_DIR, 'master_circumstances.csv'))
circ    = circ_df[(circ_df['Season']==2021)&(circ_df['Round']==22)].iloc[0]
sc_laps = set()  # not used — all laps simulated as green flag

stnds = pd.read_csv(os.path.join(DATA_DIR, 'standings_before_race.csv'))
slkp  = {}
for _, r in stnds[(stnds['Season']==2021)&(stnds['Round']==22)].iterrows():
    slkp[str(r['Driver'])] = {'dp': float(r['DriverPtsBefore']),
                               'tp': float(r['TeamPtsBefore']),
                               'team': str(r['Team'])}

pl_df = pd.read_csv(os.path.join(DATA_DIR, 'pit_loss.csv'))
auh   = pl_df[pl_df['RaceName']=='Abu Dhabi Grand Prix']
PIT_LOSS    = float(auh['pit_loss_sec'].iloc[0])    if len(auh) else 22.0
PIT_LOSS_SC = float(auh['pit_loss_sec_sc'].iloc[0]) if len(auh) else 6.0
POLE        = 88.391
LAPS        = 58
SEASON      = 2021
RND         = 22
TDRVS       = ['HAM','VER','PER','BOT']

from calibration.enumerate_strategies import estimate_race_params
avail  = sorted([c for c in laps['Compound'].dropna().unique() if c in HARDNESS],
                key=lambda c: HARDNESS.index(c))
params = estimate_race_params(laps, avail, pd.DataFrame(columns=['RaceName']), _d_by_rank, _g)


def reinit(states, sim_start):
    """Reinit CumTimes using GapToAhead_sec chain. Invalid gaps reconstructed from prev lap."""
    ref      = laps[laps['LapNumber']==sim_start].copy()
    prev_ref = laps[laps['LapNumber']==max(1,sim_start-1)].copy()
    for df in [ref, prev_ref]:
        df['GapToAhead_sec'] = pd.to_numeric(df.get('GapToAhead_sec', pd.Series()), errors='coerce')
        df['LapStart_s']     = pd.to_numeric(df['LapStart_s'],     errors='coerce')
        df['Position']       = pd.to_numeric(df['Position'],       errors='coerce')
        df['LapTime_sec']    = pd.to_numeric(df['LapTime_sec'],    errors='coerce')
    ref['PitInThisLap'] = ref.get('PitInThisLap', pd.Series(False)).astype(str)                             .str.lower().isin(['true','1','1.0'])
    ref = ref.dropna(subset=['Position']).sort_values('Position')
    ref = ref[ref['Driver'].isin(states.keys())]
    if len(ref) == 0: return

    valid_lts = pd.to_numeric(laps[laps['LapNumber']==sim_start]['LapTime_sec'], errors='coerce').dropna()
    median_lt = float(valid_lts[(valid_lts>70)&(valid_lts<200)].median()) if len(valid_lts)>0 else 90.0

    cum = 0.0
    for i, (_, row) in enumerate(ref.iterrows()):
        d = str(row['Driver'])
        if d not in states: continue
        gap = float(row['GapToAhead_sec']) if pd.notna(row.get('GapToAhead_sec')) else 999.0
        if i == 0:
            states[d]['CumTime'] = 0.0; continue
        if gap < 100.0:
            cum += gap
        else:
            prev_row = prev_ref[prev_ref['Driver']==d]
            if len(prev_row) > 0:
                prev_ls  = float(prev_row.iloc[0]['LapStart_s']) if pd.notna(prev_row.iloc[0]['LapStart_s']) else None
                pitted   = str(prev_row.iloc[0].get('PitInThisLap',False)).lower() in ['true','1','1.0']
                prev_leader = prev_ref[prev_ref['Driver'].isin(states.keys())].sort_values('Position')
                pl_ls = float(prev_leader.iloc[0]['LapStart_s']) if len(prev_leader)>0 and pd.notna(prev_leader.iloc[0]['LapStart_s']) else None
                if prev_ls is not None and pl_ls is not None:
                    cum = max(cum, max(0.0, prev_ls - pl_ls) + (PIT_LOSS if pitted else 0.0))
        states[d]['CumTime'] = max(0.0, cum)

    all_s = sorted(states.keys(), key=lambda d: states[d]['CumTime'])
    for rank, d in enumerate(all_s): states[d]['Position'] = rank+1


def one_lap(states, lap, pit_this, pit_nc, locked_pair, blocker, blocker_comp, rng):
    lf = lap / LAPS
    we = int(SEASON >= 2022)

    # GapToAhead
    by_cum = sorted(states.keys(), key=lambda d: states[d]['CumTime'])
    for i, d in enumerate(by_cum):
        states[d]['GapToAhead'] = 5.0 if (d in pit_this or i == 0) else float(
            min(max(0.0, states[d]['CumTime'] - states[by_cum[i-1]]['CumTime']), 5.0))

    # Lap times
    dlist = list(states.keys())
    lts   = predict_lt_batch([{**states[d], 'LapFraction': lf} for d in dlist], POLE, LAPS)
    lts_m = dict(zip(dlist, lts))

    # Update CumTime + tyre/fuel
    for d, lt in zip(dlist, lts):
        st = states[d]
        for lag in range(5, 1, -1):
            st[f'LapDelta_behind_{lag}'] = st.get(f'LapDelta_behind_{lag-1}', 0.0)
            st[f'LapDelta_ahead_{lag}']  = st.get(f'LapDelta_ahead_{lag-1}', 0.0)
        st['LapDelta_behind_1'] = st.get('_LapStartDelta_behind', 0.0)
        st['LapDelta_ahead_1']  = st.get('_LapStartDelta_ahead',  0.0)
        if d in pit_this:
            st['CumTime']     += lt + PIT_LOSS
            st['TyreLife']     = 1
            st['Compound']     = pit_nc[d]
            st['StintNum']    += 1
            st['StintBaseGap'] = st['LastGapToPole']
        else:
            st['CumTime']     += lt
            st['TyreLife']    += 1
        st['FuelLoad']      = max(st['FuelLoad'] - FUEL_KPL, 0.0)
        st['LastGapToPole'] = lt - POLE
        st['LapFraction']   = lf

    # GapBehind update
    by_cum2 = sorted(dlist, key=lambda d: states[d]['CumTime'])
    for i, d in enumerate(by_cum2):
        if i < len(by_cum2) - 1:
            bh = by_cum2[i+1]
            gb = max(0.0, states[bh]['CumTime'] - states[d]['CumTime'])
            states[d]['GapBehind']             = min(gb, 6.0)
            states[d]['_LapStartDelta_behind'] = gb
        else:
            states[d]['GapBehind']             = 6.0
            states[d]['_LapStartDelta_behind'] = 6.0
        if i > 0:
            ah = by_cum2[i-1]
            states[d]['_LapStartDelta_ahead'] = max(
                0.0, states[d]['CumTime'] - states[ah]['CumTime'])
        else:
            states[d]['_LapStartDelta_ahead'] = 0.0

    # Overtake model
    racing  = [d for d in dlist if d not in pit_this]
    by_cum3 = sorted(racing, key=lambda d: states[d]['CumTime'])
    pi, pidx = [], []
    for i in range(len(by_cum3) - 1):
        ah = by_cum3[i]; bh = by_cum3[i+1]
        gap = states[bh]['CumTime'] - states[ah]['CumTime']
        if 0 < gap < 3.0:
            lb = states[bh]['LastGapToPole'] + POLE
            la = states[ah]['LastGapToPole'] + POLE
            td = float(states[bh]['TyreLife'] - states[ah]['TyreLife'])
            cd = float(states[bh].get('DriverChampPos', 10) -
                       states[ah].get('DriverChampPos', 10))
            pi.append([lb-la, lb-la, float(gap), td, cd, lf, we, SEASON, 0.05])
            pidx.append((bh, ah))
    if pi:
        probs = predict_ot_batch(pi)
        for (bh, ah), p in zip(pidx, probs):
            if locked_pair and set((bh,ah)) == set(locked_pair):
                continue
            gap = states[bh]['CumTime'] - states[ah]['CumTime']
            if gap <= 0: continue
            if rng.random() < p:
                states[bh]['CumTime'] += 1.5
                states[ah]['CumTime'] += 1.5
                if blocker and ah == blocker:
                    nc = blocker_comp or states[blocker].get('Compound', 'HARD')
                    states[blocker]['pit_schedule'] = [[lap, nc]]
            else:
                states[bh]['CumTime'] = states[ah]['CumTime'] + 0.3

    # Enforce minimum gaps top-to-bottom
    by_cum4 = sorted(dlist, key=lambda d: states[d]['CumTime'])
    for i in range(1, len(by_cum4)):
        bh = by_cum4[i]; ah = by_cum4[i-1]
        if states[bh]['CumTime'] < states[ah]['CumTime'] + 0.3:
            states[bh]['CumTime'] = states[ah]['CumTime'] + 0.3

    # Recompute positions
    for rank, d in enumerate(sorted(dlist, key=lambda d: states[d]['CumTime'])):
        states[d]['Position'] = rank + 1

    return lts_m


def run_branch(label, states_in, sim_start, locked_pair=None,
               blocker=None, blocker_comp=None):
    states = copy.deepcopy(states_in)
    rng    = np.random.default_rng(42)

    print(f"\n  ── {label} ──")

    # Table header
    hdr = f"  {'Lap':>4}"
    for d in TDRVS: hdr += f"  {d+'_pos':>6} {d+'_lt':>7} {d+'_cum':>9} {d+'_gap':>7}"
    print(hdr)

    for lap in range(sim_start, LAPS+1):
        pit_this = set(); pit_nc = {}
        for d,st in states.items():
            if st['pit_schedule'] and int(st['pit_schedule'][0][0])==lap:
                _,nc=st['pit_schedule'].pop(0); pit_this.add(d); pit_nc[d]=nc

        lts_m = one_lap(states, lap, pit_this, pit_nc, locked_pair,
                        blocker, blocker_comp, rng)

        if lap==sim_start or lap==LAPS or (lap-sim_start)%3==0:
            row = f"  {lap:>4}   "
            for d in TDRVS:
                if d not in states:
                    row += f"  {'---':>6} {'---':>7} {'---':>9} {'---':>7}"; continue
                pos = int(states[d]['Position'])
                lt  = lts_m.get(d,0)+(PIT_LOSS if d in pit_this else 0)
                cum = states[d]['CumTime']
                gap = states[d]['GapToAhead']
                pit_flag = '*' if d in pit_this else ' '
                lt_str = f"{lt:>6.2f}"
                row += f"  P{pos:<2}{pit_flag}  {lt_str}  {cum:>9.1f}  {gap:>6.2f}"
            print(row)

    # Final standings + points
    final_sorted = sorted(states.items(), key=lambda x: x[1]['CumTime'])
    final_pos    = {d:i+1 for i,(d,_) in enumerate(final_sorted)}

    # Team race pts
    team_rp = {}
    for d in states:
        team = slkp.get(d,{}).get('team','?')
        rp   = get_pts(final_pos[d], SEASON)
        team_rp[team] = team_rp.get(team,0) + rp

    print(f"\n  Final positions & championship standings:")
    print(f"  {'Driver':<6} {'Pos':>4}  {'Drv_before':>11} {'Race_pts':>9} "
          f"{'Drv_after':>10}  {'Team_before':>12} {'Team_after':>11}")
    for d in TDRVS:
        if d not in states: continue
        s    = slkp.get(d,{})
        pos  = final_pos[d]
        rp   = get_pts(pos, SEASON)
        db   = s.get('dp',0); da = db+rp
        tb   = s.get('tp',0); ta = tb+team_rp.get(s.get('team','?'),0)
        team = s.get('team','?')
        print(f"  {d:<6}  P{pos:<3}  {db:>11.1f} {rp:>9.1f} "
              f"{da:>10.1f}  {tb:>12.1f} {ta:>11.1f}  ({team})")
    print()


def show_dp(title, sim_start, branches):
    """branches = list of (label, states, kwargs)"""
    print("\n" + "="*78)
    print(f"  {title}")
    print("="*78)
    states_ref = build_states(laps, sim_start, SEASON, RND, 'Abu Dhabi Grand Prix',
                               POLE, LAPS, params, avail, PIT_LOSS, 0.05)
    reinit(states_ref, sim_start)
    print(f"\n  Initial state lap {sim_start}:")
    print(f"  {'Driver':<6} {'Pos':>4} {'Compound':<10} {'TyreLife':>8} {'CumTime':>9}")
    for d,st in sorted(states_ref.items(),key=lambda x:x[1]['Position'])[:7]:
        print(f"  {d:<6} {int(st['Position']):>4} {st['Compound']:<10} "
              f"{int(st['TyreLife']):>8} {st['CumTime']:>9.1f}")
    for label, mod_fn, kwargs in branches:
        st = copy.deepcopy(states_ref)
        if mod_fn: mod_fn(st)
        run_branch(label, st, sim_start, **kwargs)


# ── DP1: FASTEST_LAP ─────────────────────────────────────────────────────────
def fl_observed(st): st['BOT']['pit_schedule']=[s for s in st['BOT']['pit_schedule'] if s[0]!=48]
def fl_cf(st):       st['BOT']['pit_schedule']=[[48,avail[-1]]]

show_dp("DP1: FASTEST_LAP | Mercedes | BOT stays out vs pits for FL | lap 48", 48, [
    ("OBSERVED — stayed_out",  fl_observed, {}),
    ("CF — pit_for_fl",        fl_cf,       {}),
])

# ── DP2: TEAM_ORDERS lap 11 ───────────────────────────────────────────────────
def to1_hs(st):
    # VER leads PER on lap 11 — give VER free air behind
    if 'VER' in st:
        st['VER']['GapBehind']=5.0
        for lag in range(1,6): st['VER'][f'LapDelta_behind_{lag}']=0.0

show_dp("DP2: TEAM_ORDERS | Red Bull | VER leads PER | lap 11", 11, [
    ("OBSERVED — hold_station", to1_hs, {'locked_pair':('VER','PER')}),
    ("CF — let_them_race",      None,   {}),
])

# ── DP3: BLOCK ────────────────────────────────────────────────────────────────
def bl_cf(st):
    # PER pits this lap instead of blocking
    per_comp = st.get('PER',{}).get('Compound','HARD')
    st['PER']['pit_schedule'] = [[15, avail[-1]]]

show_dp("DP3: BLOCK | Red Bull | PER blocks HAM | lap 15", 15, [
    ("OBSERVED — blocked",    None,  {'blocker':'PER','blocker_comp':None}),
    ("CF — pitted_optimal",   bl_cf, {}),
])

# ── DP4: TEAM_ORDERS lap 21 ───────────────────────────────────────────────────
def to2_lb(st):
    # PER leads VER — swap cumtimes/positions for let_by
    if 'PER' in st and 'VER' in st:
        pp=st['PER']['Position']; vp=st['VER']['Position']
        pc=st['PER']['CumTime'];  vc=st['VER']['CumTime']
        st['PER']['Position']=vp; st['VER']['Position']=pp
        st['PER']['CumTime']=vc;  st['VER']['CumTime']=pc

def to2_hs(st):
    if 'PER' in st:
        st['PER']['GapBehind']=5.0
        for lag in range(1,6): st['PER'][f'LapDelta_behind_{lag}']=0.0

show_dp("DP4: TEAM_ORDERS | Red Bull | PER leads VER | lap 21", 21, [
    ("CF — let_by",           to2_lb, {}),
    ("CF — hold_station",     to2_hs, {'locked_pair':('PER','VER')}),
    ("OBSERVED — let_them_race", None, {}),
])