"""
sensitivity_decision_points.py
==============================
Sensitivity analysis over the hand-tuned thresholds used in
detect_decision_points.py.

For each decision type, sweeps the relevant parameter grid (full
factorial over {low, current, high}) and records, for every parameter
combination, the resulting number of decision points and the breakdown
by observed action.

PRE-REQUISITE
-------------
Apply the small patch to detect_decision_points.py described in the
chat (adds module-level constants for the previously inline thresholds:
TEAM_ORDERS_GAP_THRESH, TEAM_ORDERS_MIN_WINDOW, TEAM_ORDERS_EXCLUDE_FIRST,
TEAM_ORDERS_BATTLE_SPIKE, TEAM_ORDERS_WITHIN_1S, TEAM_ORDERS_ROOM_BEHIND,
SC_WINDOW_EXT).

OUTPUT
------
calibration/sensitivity/<type>.csv — one row per parameter combination
with: the swept parameter values, n_total, n_<action> columns, seconds.

USAGE
-----
Put this file next to detect_decision_points.py (i.e. in `scripts/`)
and run from the project root:

    python scripts/sensitivity_decision_points.py

Run with --quick to do a single combo of each type as a sanity check
(verifies the patch is applied correctly before committing to the full
sweep).
"""
import os, sys, glob, itertools, time, argparse
from pathlib import Path
import pandas as pd

# Make the patched detect_decision_points importable
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

import detect_decision_points as ddp
from config import DATA_DIR

OUT = Path(HERE).resolve().parent / "calibration" / "sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Parameter grids — (module attribute name, [low, current, high])
# ─────────────────────────────────────────────────────────────────────────────
GRIDS = {
    'BLOCK':          [],   # no numeric thresholds to vary
    'STRATEGY_SPLIT': [],   # likewise — pure rule (season ≥ 2022, lap 1)

    'FASTEST_LAP': [
        ('FL_WINDOW',       [5,   10,  15]),
        ('FL_MIN_TYRE_AGE', [3,   5,   8]),
    ],

    'EARLY_PIT': [
        ('EARLY_PIT_GAP_MAX',  [3.0, 5.0, 8.0]),
        ('EARLY_PIT_COOLDOWN', [5,   10,  15]),
    ],

    'SC_STAY_OUT': [
        ('SC_MAX_GAP',       [8.0, 12.0, 16.0]),
        ('SC_MIN_REMAINING', [3,   5,    8]),
        ('SC_WINDOW_EXT',    [3,   6,    10]),
    ],

    'TEAM_ORDERS': [
        # Detection
        ('TEAM_ORDERS_GAP_THRESH',    [2.0, 4.0, 6.0]),
        ('TEAM_ORDERS_MIN_WINDOW',    [2,   3,   5]),
        # Observation
        ('TEAM_ORDERS_BATTLE_SPIKE',  [0.5, 1.0, 2.0]),
        ('TEAM_ORDERS_WITHIN_1S',     [0.5, 1.0, 1.5]),
        ('TEAM_ORDERS_ROOM_BEHIND',   [1.0, 1.5, 2.5]),
    ],
}

TYPE_ORDER = ['BLOCK', 'STRATEGY_SPLIT', 'FASTEST_LAP',
              'EARLY_PIT', 'SC_STAY_OUT', 'TEAM_ORDERS']


# ─────────────────────────────────────────────────────────────────────────────
def report_grid():
    """Print combinations per type and the grand total."""
    print("Combinations per decision type:")
    total = 0
    for t in TYPE_ORDER:
        n = 1
        for _, vals in GRIDS[t]:
            n *= len(vals)
        print(f"  {t:18s} {n:>6d}")
        total += n
    print(f"  {'─'*24}")
    print(f"  {'GRAND TOTAL':18s} {total:>6d}")
    return total


def verify_patch_applied():
    """Confirm every attribute we plan to monkey-patch exists on the module."""
    missing = []
    for t in TYPE_ORDER:
        for name, _ in GRIDS[t]:
            if not hasattr(ddp, name):
                missing.append(name)
    if missing:
        raise RuntimeError(
            "These attributes are not present on detect_decision_points — "
            "the sensitivity patch has not been applied:\n  "
            + "\n  ".join(missing)
        )
    print("Patch verified: all swept constants are present on ddp module.")


def load_data():
    """Load pairs, circumstances, and every race's laps into memory once."""
    pairs         = pd.read_csv(os.path.join(DATA_DIR, 'target_pairs.csv'))
    circumstances = pd.read_csv(os.path.join(DATA_DIR, 'master_circumstances.csv'))
    lap_files = sorted(glob.glob(os.path.join(DATA_DIR, 'laps_*.csv')))
    print(f"Loading {len(lap_files)} race lap files into memory ...")
    races = []
    for f in lap_files:
        laps = pd.read_csv(f, low_memory=False)
        if len(laps) == 0:
            continue
        s = int(laps['Season'].iloc[0])
        r = int(laps['Round'].iloc[0])
        pr = pairs[(pairs['Season'] == s) & (pairs['Round'] == r)]
        if len(pr) == 0:
            continue
        races.append((s, r, laps, pr.iloc[0]))
    print(f"  {len(races)} races loaded.\n")
    return races, circumstances


def run_one_combo(races, circumstances, target_type):
    """Run detect_for_race over all races with the current module-level
    constants. Returns a dict {n_total, n_<action>: count, …} restricted
    to the target decision type."""
    all_pts = []
    for s, r, laps, pair_row in races:
        try:
            dps = ddp.detect_for_race(s, r, laps.copy(), pair_row,
                                      circumstances, None)
            all_pts.extend(dps)
        except Exception:
            # Skip races that fail under extreme parameter values
            pass
    df = pd.DataFrame(all_pts)
    if df.empty or 'Type' not in df.columns:
        return {'n_total': 0}
    sub = df[df['Type'] == target_type]
    out = {'n_total': len(sub)}
    if 'ObservedAction' in sub.columns:
        for act, cnt in sub['ObservedAction'].value_counts().items():
            out[f'n_{act}'] = int(cnt)
    return out


def sweep_type(target_type, races, circumstances, quick=False):
    """Full-factorial sweep for one type. Restores the original module
    constants when finished."""
    grid = GRIDS[target_type]
    names  = [g[0] for g in grid]
    values = [g[1] for g in grid]

    # Snapshot originals so we can restore them
    saved = {n: getattr(ddp, n) for n in names}

    combos = list(itertools.product(*values)) if grid else [()]
    if quick:
        combos = combos[:1]
    n_combos = len(combos)
    print(f"\n──  {target_type}: {n_combos} combo{'' if n_combos == 1 else 's'}  ──")

    rows = []
    t_start = time.time()
    for i, combo in enumerate(combos, 1):
        for n, v in zip(names, combo):
            setattr(ddp, n, v)
        t0 = time.time()
        res = run_one_combo(races, circumstances, target_type)
        t1 = time.time()

        row = dict(zip(names, combo))
        row.update(res)
        row['seconds'] = round(t1 - t0, 2)
        rows.append(row)

        # Progress: every combo for small types, every 10 for big ones
        report = (n_combos <= 30) or (i % 10 == 0) or (i == n_combos)
        if report:
            elapsed = time.time() - t_start
            eta = elapsed / i * (n_combos - i)
            print(f"  {i:>3d}/{n_combos}   n_total={res.get('n_total', 0):<5d}  "
                  f"({t1 - t0:5.1f}s)   elapsed {elapsed/60:5.1f}m   "
                  f"ETA {eta/60:5.1f}m")

    # Restore originals
    for n, v in saved.items():
        setattr(ddp, n, v)

    out_df = pd.DataFrame(rows)
    # Stable column order: parameters first, then n_total, then n_<action>s, then seconds
    cols = list(names)
    cols += [c for c in out_df.columns if c.startswith('n_') and c != 'n_total']
    cols = names + (['n_total'] if 'n_total' in out_df.columns else []) + \
           sorted(c for c in out_df.columns if c.startswith('n_') and c != 'n_total') + \
           ['seconds']
    cols = [c for c in cols if c in out_df.columns]
    out_df = out_df[cols]

    out_path = OUT / f"{target_type.lower()}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  → {out_path}   ({len(out_df)} rows)")
    return out_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true',
                    help='Run only one combo per type as a sanity check.')
    ap.add_argument('--only', type=str, default=None,
                    help='Comma-separated list of types to sweep '
                         '(default: all).')
    args = ap.parse_args()

    grand = report_grid()
    print()
    verify_patch_applied()

    if args.quick:
        print("\n(--quick) Running ONE combo per type to verify wiring.\n")

    races, circumstances = load_data()

    if args.only:
        wanted = {t.strip().upper() for t in args.only.split(',')}
        types_to_run = [t for t in TYPE_ORDER if t in wanted]
    else:
        types_to_run = TYPE_ORDER

    for t in types_to_run:
        sweep_type(t, races, circumstances, quick=args.quick)

    print(f"\n✓ Sweep complete. Per-type CSVs in {OUT}")


if __name__ == '__main__':
    main()