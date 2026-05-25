"""Audit master_laps.csv for lap time model feature availability."""
import sys, os, pandas as pd, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DATA_DIR

# Read a sample chunk
df = pd.read_csv(os.path.join(DATA_DIR, 'master_laps.csv'),
                 nrows=50000, low_memory=False)

print(f"Columns ({len(df.columns)}):")
for col in df.columns:
    n_null = df[col].isna().sum()
    n_uniq = df[col].nunique()
    dtype  = df[col].dtype
    sample = str(df[col].dropna().iloc[0]) if df[col].notna().any() else 'ALL NULL'
    print(f"  {col:35s} dtype={str(dtype):10s} nulls={n_null:6d} "
          f"unique={n_uniq:6d} sample={sample[:30]}")

print(f"\nTotal rows in sample: {len(df)}")
print(f"\nLapTime_sec stats:")
lt = pd.to_numeric(df['LapTime_sec'], errors='coerce')
print(lt.describe())

print(f"\nSeason distribution:")
print(df['Season'].value_counts().sort_index())

print(f"\nTrackStatus unique values:")
print(df['TrackStatus'].value_counts().head(20))
