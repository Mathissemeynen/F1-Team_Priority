"""
scripts/collect_results.py

Pulls race results for all seasons 2018-2026.
- Saves incrementally after every race — safe to interrupt and resume.
- On RateLimitExceededError: saves progress and exits with code 2
  so the pipeline knows to wait and retry rather than skipping forward.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import fastf1
import pandas as pd
from tqdm import tqdm
from fastf1.req import RateLimitExceededError
from config import CACHE_DIR, DATA_DIR, SEASONS, API_DELAY_SECONDS

fastf1.Cache.enable_cache(CACHE_DIR)

OUTPUT_FILE = os.path.join(DATA_DIR, 'all_results.csv')

if os.path.exists(OUTPUT_FILE):
    existing = pd.read_csv(OUTPUT_FILE)
    done_keys = set(zip(existing['Season'].astype(int), existing['Round'].astype(int)))
    print(f"Resuming — {len(done_keys)} races already downloaded.")
else:
    existing = pd.DataFrame()
    done_keys = set()

all_results = [existing] if not existing.empty else []

def save_progress():
    if all_results:
        pd.concat(all_results, ignore_index=True).to_csv(OUTPUT_FILE, index=False)

for year in SEASONS:
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except RateLimitExceededError as e:
        print(f"Rate limit hit fetching schedule for {year}: {e}")
        save_progress()
        sys.exit(2)  # exit code 2 = rate limited; pipeline waits and retries
    except Exception as e:
        print(f"Could not fetch schedule for {year}: {e}")
        continue  # genuine non-rate-limit error: skip season

    races = schedule[schedule['EventFormat'] != 'testing'].copy()

    for _, event in tqdm(races.iterrows(), total=len(races), desc=f'{year}'):
        rnd = int(event['RoundNumber'])
        key = (year, rnd)

        if key in done_keys:
            continue

        try:
            session = fastf1.get_session(year, rnd, 'R')
            session.load(telemetry=False, weather=False, messages=False)

            res = session.results[['Abbreviation', 'TeamName', 'Position', 'Points']].copy()
            res['Season'] = year
            res['Round'] = rnd
            res['RaceName'] = event['EventName']
            res['TotalLaps'] = (
                session.laps['LapNumber'].max() if len(session.laps) > 0 else None
            )

            all_results.append(res)
            done_keys.add(key)
            save_progress()

        except RateLimitExceededError as e:
            print(f"Rate limit hit at {year} R{rnd} ({event['EventName']}): {e}")
            save_progress()
            sys.exit(2)  # stop immediately; resume picks up from here next run

        except Exception as e:
            print(f"Skipping {year} R{rnd} ({event['EventName']}): {e}")

        time.sleep(API_DELAY_SECONDS)

print(f"Done. Total rows saved: {sum(len(r) for r in all_results)}")
sys.exit(0)
