"""
topup_simulations.py
====================
Tops up Monte Carlo simulations to a target count for every decision
point in counterfactual_timelines.csv, then updates base_table.csv.

For each (decision point × branch):
  - reads current N_runs and averaged metrics from timelines CSV
  - runs (TARGET_N_SIMS - N_runs) additional simulations
  - combines old and new using weighted mean
  - writes the updated row back to timelines CSV immediately
  - updates the corresponding br_* columns in base_table CSV

NOTE: TP_low / TP_high are NOT updated here — rerun find_istp_v4.py
      after this script finishes to refresh the ISTP intervals.

Run from project root:
  python calibration/topup_simulations.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

TARGET_N_SIMS = 200   # ← set your desired total simulation count here

BASE             = Path(__file__).resolve().parent
TIMELINES_PATH   = BASE / "counterfactual_timelines.csv"
BASE_TABLE_PATH  = BASE / "base_table.csv"
DP_PATH          = BASE / "decision_points.csv"

# ── Metric columns: timelines column → base_table branch-column suffix ────────
METRIC_MAP = {
    "DeltaConstructors":  "DC",
    "DeltaDrivers":       "DD",
    "FinalPos_d1own":     "FinalPos_d1own",
    "FinalPos_d2":        "FinalPos_d2",
    "FinalPos_d1opp":     "FinalPos_d1opp",
    "Post_Pts_OwnTeam":   "PostPts_OwnTeam",
    "Post_Pts_OppTeam":   "PostPts_OppTeam",
    "Post_Pts_d1own":     "PostPts_d1own",
    "Post_Pts_d1opp":     "PostPts_d1opp",
}

# ══════════════════════════════════════════════════════════════════════════════
# LOAD SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════

print("="*65)
print(f"Topup simulations to TARGET = {TARGET_N_SIMS}")
print(f"Started: {datetime.now().strftime('%H:%M:%S')}")
print("="*65)

print("\nImporting simulator...")
import simulate_counterfactual as sim
print(f"  Simulator loaded. Current default N_runs = {sim.N_RUNS_DEFAULT}")

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

timelines  = pd.read_csv(TIMELINES_PATH)
base_table = pd.read_csv(BASE_TABLE_PATH)
dp_all     = pd.read_csv(DP_PATH)

print(f"\n  Timelines:   {len(timelines):,} rows  ({timelines['N_runs'].unique()} unique N_runs values)")
print(f"  Base table:  {len(base_table):,} rows")
print(f"  Dec. points: {len(dp_all):,} rows")

# Decision points that need topping up
needs_topup = timelines[timelines["N_runs"] < TARGET_N_SIMS].copy()
dp_keys     = (needs_topup
               .groupby(["Season","Round","Team","DecisionLap","Type"])
               .size()
               .reset_index()[["Season","Round","Team","DecisionLap","Type"]])

print(f"\n  Decision points needing top-up: {len(dp_keys)}")
print(f"  (already at target or above:    "
      f"{timelines.groupby(['Season','Round','Team','DecisionLap','Type']).first()['N_runs'].ge(TARGET_N_SIMS).sum()})")

if len(dp_keys) == 0:
    print(f"\n  All decision points already have >= {TARGET_N_SIMS} simulations. Done.")
    sys.exit(0)

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def weighted_mean(old_val, old_n, new_val, new_n):
    return (old_val * old_n + new_val * new_n) / (old_n + new_n)

def timeline_key(row):
    """Tuple key for a timelines row."""
    return (int(row["Season"]), int(row["Round"]),
            str(row["Team"]), int(row["DecisionLap"]),
            str(row["Type"]))

def find_dp_row(season, rnd, team, dec_lap, dp_type):
    """Find the matching decision_points row for process_dp."""
    mask = (
        (dp_all["Season"] == season) &
        (dp_all["Round"]  == rnd) &
        (dp_all["Team"]   == team) &
        (dp_all["Type"]   == dp_type)
    )
    # DecisionLap column name may vary
    for lap_col in ["Lap", "DecisionLap"]:
        if lap_col in dp_all.columns:
            mask = mask & (dp_all[lap_col] == dec_lap)
            break
    matches = dp_all[mask]
    return matches.iloc[0] if len(matches) > 0 else None

def base_table_key(season, rnd, team, dec_lap, dp_type):
    """Boolean mask into base_table for one decision point."""
    mask = (
        (base_table["Season"]      == season) &
        (base_table["Round"]       == rnd) &
        (base_table["Team"]        == team) &
        (base_table["Type"]        == dp_type)
    )
    for lap_col in ["DecisionLap", "Lap"]:
        if lap_col in base_table.columns:
            mask = mask & (base_table[lap_col] == dec_lap)
            break
    return mask

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

n_total    = len(dp_keys)
n_done     = 0
n_skipped  = 0
n_errors   = 0

for _, key_row in dp_keys.iterrows():
    season  = int(key_row["Season"])
    rnd     = int(key_row["Round"])
    team    = str(key_row["Team"])
    dec_lap = int(key_row["DecisionLap"])
    dp_type = str(key_row["Type"])

    n_done += 1
    print(f"\n[{n_done}/{n_total}]  {season} R{rnd} {team} L{dec_lap} {dp_type}")

    # ── 1. Find decision_points row ──────────────────────────────────────────
    dp_row = find_dp_row(season, rnd, team, dec_lap, dp_type)
    if dp_row is None:
        print(f"  SKIP — no matching row in decision_points.csv")
        n_skipped += 1
        continue

    # ── 2. Check current N_runs ──────────────────────────────────────────────
    tl_mask = (
        (timelines["Season"]      == season) &
        (timelines["Round"]       == rnd) &
        (timelines["Team"]        == team) &
        (timelines["DecisionLap"] == dec_lap) &
        (timelines["Type"]        == dp_type)
    )
    old_rows = timelines[tl_mask]
    if old_rows.empty:
        print(f"  SKIP — no matching rows in timelines")
        n_skipped += 1
        continue

    current_n  = int(old_rows["N_runs"].iloc[0])
    n_extra    = TARGET_N_SIMS - current_n
    if n_extra <= 0:
        print(f"  Already at {current_n} sims — skipping")
        continue

    print(f"  Current: {current_n} sims  →  running {n_extra} more  "
          f"→  total {TARGET_N_SIMS}")

    # ── 3. Run additional simulations ────────────────────────────────────────
    try:
        new_results_raw = sim.process_dp(dp_row, n_runs=n_extra)
        new_results     = pd.DataFrame(new_results_raw) if new_results_raw else pd.DataFrame()
    except Exception as e:
        print(f"  ERROR in process_dp: {e}")
        n_errors += 1
        continue

    if new_results.empty:
        print(f"  WARNING: process_dp returned no results — skipping")
        n_skipped += 1
        continue

    print(f"  New results: {len(new_results)} branches")

    # ── 4. Combine old and new using weighted mean ───────────────────────────
    for _, new_row in new_results.iterrows():
        timeline_name = str(new_row.get("Timeline", new_row.get("timeline", "")))

        # Find the matching old timelines row
        old_mask = tl_mask & (timelines["Timeline"] == timeline_name)
        if timelines[old_mask].empty:
            # New branch appeared — just append
            new_entry = new_row.copy()
            new_entry["N_runs"] = n_extra
            timelines = pd.concat([timelines, pd.DataFrame([new_entry])],
                                  ignore_index=True)
            print(f"    {timeline_name}: new branch, added with n={n_extra}")
            continue

        old_idx = timelines[old_mask].index[0]
        old_n   = int(timelines.loc[old_idx, "N_runs"])
        new_n   = n_extra
        total_n = old_n + new_n

        # Update each metric column
        updated = {}
        for tl_col in METRIC_MAP:
            if tl_col in timelines.columns and tl_col in new_row.index:
                old_val = float(timelines.loc[old_idx, tl_col])
                new_val = float(new_row[tl_col])
                combined = weighted_mean(old_val, old_n, new_val, new_n)
                timelines.loc[old_idx, tl_col] = round(combined, 6)
                updated[tl_col] = combined

        timelines.loc[old_idx, "N_runs"] = total_n

        print(f"    {timeline_name:20s}  "
              f"DC: {updated.get('DeltaConstructors', float('nan')):+.3f}  "
              f"DD: {updated.get('DeltaDrivers', float('nan')):+.3f}  "
              f"n: {old_n}→{total_n}")

        # ── 5. Update base_table immediately ─────────────────────────────────
        bt_mask  = base_table_key(season, rnd, team, dec_lap, dp_type)
        bt_rows  = base_table[bt_mask]
        if bt_rows.empty:
            continue

        bt_idx = bt_rows.index[0]
        branch = timeline_name.replace("-", "_").replace(" ", "_")

        for tl_col, bt_suffix in METRIC_MAP.items():
            bt_col = f"br_{branch}_{bt_suffix}"
            if bt_col in base_table.columns and tl_col in timelines.columns:
                base_table.loc[bt_idx, bt_col] = timelines.loc[old_idx, tl_col]

    # ── 6. Write both CSVs after each decision point ─────────────────────────
    timelines.to_csv(TIMELINES_PATH, index=False)
    base_table.to_csv(BASE_TABLE_PATH, index=False)
    print(f"  ✓ CSVs updated")

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("DONE")
print("="*65)
print(f"  Finished:  {datetime.now().strftime('%H:%M:%S')}")
print(f"  Processed: {n_done}")
print(f"  Skipped:   {n_skipped}")
print(f"  Errors:    {n_errors}")
print(f"\n  N_runs distribution in updated timelines:")
print(f"  {timelines['N_runs'].value_counts().sort_index().to_dict()}")
print(f"\n  REMINDER: rerun find_istp_v4.py to refresh TP_low / TP_high")
print("="*65)
