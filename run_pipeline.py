"""
run_pipeline.py

Reproduces the full thesis pipeline end-to-end. Each step is idempotent and
can be re-run safely.

Pipeline overview:
  1.  collect_laps              FastF1 -> data/laps_YYYY_RR.csv
  2.  collect_results           FastF1 -> data/all_results.csv
  3.  build_standings           all_results.csv -> standings_before_race.csv
  4.  estimate_pit_loss         laps_*.csv -> pit_loss.csv
  5.  estimate_sc_params        laps_*.csv -> sc_prob.csv  (optional, not
                                  used by current sim — kept for completeness)
  6.  identify_target_pairs     standings + laps -> target_pairs.csv
  7.  add_pole_times            FastF1 + master_circumstances.csv (in place)
  8.  build_master              all parameter tables -> master_laps.csv
  9.  build_laptime_dataset     master_laps + master_circumstances ->
                                  laptime_model_dataset.csv
  10. build_overtake_dataset    laps + standings -> overtake_dataset.csv
  11. train_laptime_model       laptime_model_dataset.csv -> models/laptime_model.pkl
  12. train_overtake_model      overtake_dataset.csv -> models/overtake_model.pkl
  13. detect_decision_points    laps + standings + circumstances ->
                                  calibration/decision_points.csv
                                  (also syncs counterfactual_timelines.csv
                                   if it exists)
  14. simulate_counterfactual   decision_points + models + all ref tables ->
                                  calibration/counterfactual_timelines.csv
  15. find_istp                 counterfactual_timelines.csv ->
                                  calibration/istp_results.csv

Run a single step:
    python run_pipeline.py --step 13

Run from a step onwards:
    python run_pipeline.py --from-step 13

Run everything:
    python run_pipeline.py

Skip steps that require FastF1 (collect_laps, collect_results, add_pole_times)
if you already have the raw data:
    python run_pipeline.py --skip-fastf1
"""
import sys, os, argparse, subprocess, time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON    = sys.executable   # use the same interpreter that's running this

# (step_number, label, command, requires_fastf1)
STEPS = [
    (1,  "collect_laps",              ['scripts/collect_laps.py'],              True),
    (2,  "collect_results",           ['scripts/collect_results.py'],           True),
    (3,  "build_summary_csvs",         ['scripts/build_summary_csvs.py'],        True),
    (4,  "build_standings",            ['scripts/build_standings.py'],           False),
    (5,  "estimate_pit_loss",          ['scripts/estimate_pit_loss.py'],         False),
    (6,  "estimate_sc_params",         ['scripts/estimate_sc_params.py'],        False),
    (7,  "identify_target_pairs",      ['scripts/identify_target_pairs.py'],     False),
    (8,  "add_pole_times",             ['scripts/add_pole_times.py'],            True),
    (9,  "build_master",               ['scripts/build_master.py'],              False),
    (10, "build_laptime_dataset",      ['scripts/build_laptime_dataset.py'],     False),
    (11, "build_overtake_dataset",     ['scripts/build_overtake_dataset.py'],    False),
    (12, "train_laptime_model",        ['scripts/train_laptime_model.py'],       False),
    (13, "train_overtake_model",       ['scripts/train_overtake_model.py'],      False),
    (14, "detect_decision_points",     ['scripts/detect_decision_points.py'],    False),
    (15, "simulate_counterfactual",    ['calibration/simulate_counterfactual.py',
                                        '--n-runs', '50'],                       False),
    (16, "find_istp",                  ['calibration/find_istp.py'],             False),
    (17, "build_base_table",           ['calibration/build_base_table.py'],      False),
]


def run_step(step_num, label, cmd_parts, requires_fastf1, skip_fastf1):
    if requires_fastf1 and skip_fastf1:
        print(f"\n── Step {step_num:2d}: {label} ── SKIPPED (--skip-fastf1)")
        return True

    script = cmd_parts[0]
    extra  = cmd_parts[1:]
    full_path = os.path.join(REPO_ROOT, script)
    if not os.path.exists(full_path):
        print(f"\n── Step {step_num:2d}: {label} ── ERROR: {script} not found")
        return False

    print(f"\n══════════════════════════════════════════════════════════════")
    print(f"  Step {step_num:2d}/{len(STEPS)}: {label}")
    print(f"  Command: python {script} {' '.join(extra)}")
    print(f"══════════════════════════════════════════════════════════════")
    t0 = time.time()
    result = subprocess.run(
        [PYTHON, full_path] + extra,
        cwd=REPO_ROOT,
        check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n  Step {step_num} FAILED (exit code {result.returncode}) "
              f"after {elapsed:.1f}s")
        return False
    print(f"\n  Step {step_num} done in {elapsed:.1f}s")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step',         type=int, help='Run only this step')
    ap.add_argument('--from-step',    type=int, help='Run from this step onwards')
    ap.add_argument('--skip-fastf1',  action='store_true',
                    help='Skip steps that require the FastF1 API (use cached data)')
    ap.add_argument('--list',         action='store_true',
                    help='List steps and exit')
    args = ap.parse_args()

    if args.list:
        print("Pipeline steps:")
        for n, label, cmd, needs_f1 in STEPS:
            tag = " [FastF1]" if needs_f1 else ""
            print(f"  {n:2d}. {label}{tag}")
            print(f"        {' '.join(cmd)}")
        return

    # Determine which steps to run
    if args.step is not None:
        to_run = [s for s in STEPS if s[0] == args.step]
        if not to_run:
            print(f"No step {args.step}")
            sys.exit(1)
    elif args.from_step is not None:
        to_run = [s for s in STEPS if s[0] >= args.from_step]
    else:
        to_run = STEPS

    print(f"Running {len(to_run)} step(s)")
    t_total = time.time()
    for step_num, label, cmd, requires_f1 in to_run:
        ok = run_step(step_num, label, cmd, requires_f1, args.skip_fastf1)
        if not ok:
            print(f"\nPipeline halted at step {step_num}.")
            sys.exit(1)
    print(f"\n\nPipeline complete in {(time.time()-t_total)/60:.1f} minutes.")


if __name__ == '__main__':
    main()